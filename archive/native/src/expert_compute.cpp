// SPDX-License-Identifier: MIT
#include "ps5_native/expert_compute.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void supported(const ExpertSpan& r) {
    const uint64_t row = quant_row_bytes(r.type,r.columns);
    require(r.row_bytes >= row, "expert compute row stride too short");
}
}
ExpertCompute::ExpertCompute(VulkanCompute& gpu, const std::vector<ExpertLayer>& layers,
                             std::vector<std::shared_ptr<ReadSource>> sources, uint32_t tokens, ExpertStreamConfig config)
    : gpu_(gpu), max_tokens_(tokens), layers_(layers) {
    require(!layers.empty() && tokens > 0 && tokens <= 32 && config.memory.empty(), "invalid expert compute configuration");
    hidden_ = layers[0].roles[0].columns; intermediate_ = layers[0].roles[0].rows;
    require(hidden_ && intermediate_, "empty expert compute geometry");
    size_t largest = 0;
    for (const auto& layer : layers) {
        const auto& g = layer.roles[0]; const auto& u = layer.roles[1]; const auto& d = layer.roles[2];
        require(g.columns == hidden_ && g.rows == intermediate_ && u.columns == hidden_ && u.rows == intermediate_ &&
                d.columns == intermediate_ && d.rows == hidden_, "inconsistent expert compute shapes");
        for (const auto& role : layer.roles) supported(role);
        largest = std::max(largest, expert_stage_bytes(layer));
    }
    require(config.slots && largest <= config.max_stage_bytes / config.slots, "expert compute staging exceeds budget");
    if (config.proportional_classes) {
        // One class per distinct layer payload; every layer gets the same number
        // of slots, so the budget buys ~average-size slots instead of the largest.
        std::vector<std::pair<size_t, uint32_t>> sizes;   // payload, layers using it
        uint64_t per_layer = 0;
        for (const auto& layer : layers) {
            const size_t s = expert_stage_bytes(layer);
            per_layer += s;
            auto it = std::find_if(sizes.begin(), sizes.end(), [&](const auto& e) { return e.first == s; });
            if (it == sizes.end()) sizes.push_back({s, 1}); else ++it->second;
        }
        std::sort(sizes.begin(), sizes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const uint64_t budget = uint64_t(config.slots) * largest;   // what the plan granted
        const uint64_t each = std::max<uint64_t>(1, budget / per_layer);   // slots per layer
        config.classes.clear();
        size_t total = 0;
        uint64_t bytes = 0;
        for (const auto& [size, count] : sizes) {
            const uint32_t n = uint32_t(std::max<uint64_t>(1, each * count));
            config.classes.push_back({size, n});
            total += n;
            bytes += uint64_t(n) * size;
        }
        require(total <= 8192 && bytes <= budget, "proportional expert classes exceed the staging budget");
        // One buffer per class; a slot is a 256-byte aligned range of it.
        for (const auto& entry : config.classes) {
            const uint64_t stride = (uint64_t(entry.bytes) + 255) & ~uint64_t(255);
            require(stride * entry.slots <= UINT32_MAX, "expert class buffer exceeds 4 GiB");
            auto buffer = std::make_shared<ComputeBuffer>(gpu_.make_buffer(stride * entry.slots));
            auto* base = static_cast<uint8_t*>(buffer->data());
            for (uint32_t n = 0; n < entry.slots; ++n) {
                config.memory.push_back({buffer, base + n * stride, size_t(entry.bytes)});
                slot_buffer_.push_back(buffer.get());
                slot_offset_.push_back(n * stride);
            }
            class_buffers_.push_back(std::move(buffer));
        }
        size_t allocated = 0;
        for (const auto& m : config.memory) allocated += m.bytes;
        config.cache_slots = config.cache_slots + total - config.slots;   // keep the same in-flight margin
        config.slots = total;
        config.max_stage_bytes = std::max<size_t>(config.max_stage_bytes, allocated);
    } else {
        for (size_t i = 0; i < config.slots; ++i) {
            auto buffer = std::make_shared<ComputeBuffer>(gpu_.make_buffer(largest));
            config.memory.push_back({buffer, buffer->data(), buffer->bytes()});
            slot_buffer_.push_back(buffer.get());
            slot_offset_.push_back(0);
            slots_.push_back(std::move(buffer));
        }
    }
    grid_ = &gpu_.quant_grid();
    input_ = gpu_.make_buffer(uint64_t(hidden_) * tokens * 4);
    output_ = gpu_.make_buffer(uint64_t(hidden_) * tokens * 4);
    gate_ = gpu_.make_buffer(uint64_t(intermediate_) * tokens * 4);
    up_ = gpu_.make_buffer(uint64_t(intermediate_) * tokens * 4);
    activation_ = gpu_.make_buffer(uint64_t(intermediate_) * tokens * 4);
    stream_ = std::make_unique<ExpertStream>(layers, std::move(sources), std::move(config));
}
void ExpertCompute::set_profile(Profile* profile) {
    profile_ = profile;
    if (stream_) stream_->set_profile(profile);
}

const ExpertLayer& ExpertCompute::layer_plan(uint32_t index) const {
    require(index<layers_.size(),"expert layer index outside executor");return layers_[index];
}
const float* ExpertCompute::evaluate(const ExpertLease& lease, const float* input, uint32_t tokens) {
    require(input && tokens && tokens <= max_tokens_, "expert compute token/input limit");
    require(lease && lease.slot() < slot_buffer_.size() &&
            lease.data() == static_cast<uint8_t*>(slot_buffer_[lease.slot()]->data()) + slot_offset_[lease.slot()],
            "expert lease belongs to another executor");
    auto* packed = slot_buffer_[lease.slot()];
    const uint64_t base = slot_offset_[lease.slot()];
    std::memcpy(input_.data(), input, uint64_t(hidden_) * tokens * 4);
    std::vector<VulkanCompute::OperatorCall> calls;
    calls.reserve(4);
    auto matrix = [&](size_t role, ComputeBuffer& x, ComputeBuffer& y) {
        const auto& span = lease.role(role);
        require(base + lease.role_offset(role) <= UINT32_MAX, "expert shader offset overflow");
        OperatorParams p;
        p.width = span.columns; p.rows = span.rows; p.tokens = tokens; p.type = span.type;
        p.row_bytes = span.row_bytes; p.byte_offset = static_cast<uint32_t>(base + lease.role_offset(role));
        calls.push_back({(tokens >= 4 ? Operator::quant_rows_tiled : Operator::quant_rows), {packed, &x, &y, grid_}, p});
    };
    matrix(0, input_, gate_);
    matrix(1, input_, up_);
    OperatorParams activation;
    activation.width = intermediate_; activation.tokens = tokens;
    calls.push_back({Operator::elementwise, {&gate_, &up_, &activation_, grid_}, activation});
    matrix(2, activation_, output_);
    gpu_.dispatch_batch(calls);
    return static_cast<const float*>(output_.data());
}

void ExpertCompute::evaluate_group(const ExpertLease* const* leases, const float* const* inputs,
                                   const uint32_t* tokens, size_t count, const float** outputs) {
    require(leases && inputs && tokens && outputs && count && count <= kGroup, "invalid expert group");
    bool one_token = true;
    for (size_t e = 0; e < count; ++e) one_token = one_token && tokens[e] == 1;
    if (count >= 2 && one_token && evaluate_grouped(leases, inputs, count, outputs)) return;
    while (group_.size() < count) {
        // Allocated on first use, at the window size, so a caller that never
        // groups pays nothing.
        group_.push_back({gpu_.make_buffer(uint64_t(hidden_) * max_tokens_ * 4),
                          gpu_.make_buffer(uint64_t(intermediate_) * max_tokens_ * 4),
                          gpu_.make_buffer(uint64_t(intermediate_) * max_tokens_ * 4),
                          gpu_.make_buffer(uint64_t(intermediate_) * max_tokens_ * 4),
                          gpu_.make_buffer(uint64_t(hidden_) * max_tokens_ * 4)});
    }
    std::vector<VulkanCompute::OperatorCall> calls;
    calls.reserve(4 * count);
    for (size_t e = 0; e < count; ++e) {
        const ExpertLease& lease = *leases[e];
        const uint32_t nt = tokens[e];
        require(inputs[e] && nt && nt <= max_tokens_, "expert compute token/input limit");
        require(lease && lease.slot() < slot_buffer_.size() &&
                lease.data() == static_cast<uint8_t*>(slot_buffer_[lease.slot()]->data()) + slot_offset_[lease.slot()],
                "expert lease belongs to another executor");
        auto* packed = slot_buffer_[lease.slot()];
        const uint64_t base = slot_offset_[lease.slot()];
        auto& set = group_[e];
        std::memcpy(set.input.data(), inputs[e], uint64_t(hidden_) * nt * 4);
        auto matrix = [&](size_t role, ComputeBuffer& x, ComputeBuffer& y) {
            const auto& span = lease.role(role);
            require(base + lease.role_offset(role) <= UINT32_MAX, "expert shader offset overflow");
            OperatorParams p;
            p.width = span.columns; p.rows = span.rows; p.tokens = nt; p.type = span.type;
            p.row_bytes = span.row_bytes; p.byte_offset = static_cast<uint32_t>(base + lease.role_offset(role));
            calls.push_back({(nt >= 4 ? Operator::quant_rows_tiled : Operator::quant_rows), {packed, &x, &y, grid_}, p});
        };
        matrix(0, set.input, set.gate);
        matrix(1, set.input, set.up);
        OperatorParams activation;
        activation.width = intermediate_; activation.tokens = nt;
        calls.push_back({Operator::elementwise, {&set.gate, &set.up, &set.activation, grid_}, activation});
        matrix(2, set.activation, set.output);
    }
    gpu_.dispatch_batch(calls);
    for (size_t e = 0; e < count; ++e) outputs[e] = static_cast<const float*>(group_[e].output.data());
}

// All experts of one layer, one token each, from one slot buffer: gate, up,
// SiLU*up and down as four dispatches for the whole group instead of four per
// expert. Returns false (nothing done) when the group does not qualify; the
// caller then uses the per-expert path.
bool ExpertCompute::evaluate_grouped(const ExpertLease* const* leases, const float* const* inputs, size_t count,
                                     const float** outputs) {
    ComputeBuffer* buffer = nullptr;
    const ExpertLayer* layer = nullptr;
    for (size_t e = 0; e < count; ++e) {
        const ExpertLease& lease = *leases[e];
        if (!lease || lease.slot() >= slot_buffer_.size()) return false;
        if (lease.data() != static_cast<uint8_t*>(slot_buffer_[lease.slot()]->data()) + slot_offset_[lease.slot()])
            return false;
        if (!buffer) buffer = slot_buffer_[lease.slot()];
        else if (buffer != slot_buffer_[lease.slot()]) return false;   // experts in different class buffers
        for (size_t r = 0; r < 3; ++r) {
            const auto& span = lease.role(r);
            const auto& first = leases[0]->role(r);
            if (span.type != first.type || span.columns != first.columns || span.rows != first.rows ||
                span.row_bytes != first.row_bytes) return false;
        }
    }
    (void) layer;
    for (size_t r = 0; r < 3; ++r) {
        const auto& span = leases[0]->role(r);
        if (!gpu_.group_supported(span.type, span.columns)) return false;
    }
    if (!group_ready_) {
        group_input_ = gpu_.make_buffer(uint64_t(hidden_) * kGroup * 4);
        group_gate_ = gpu_.make_buffer(uint64_t(intermediate_) * kGroup * 4);
        group_up_ = gpu_.make_buffer(uint64_t(intermediate_) * kGroup * 4);
        group_activation_ = gpu_.make_buffer(uint64_t(intermediate_) * kGroup * 4);
        group_output_ = gpu_.make_buffer(uint64_t(hidden_) * kGroup * 4);
        group_ready_ = true;
    }
    // One input row per expert (the MoE gives each expert its own copy).
    for (size_t e = 0; e < count; ++e)
        std::memcpy(static_cast<float*>(group_input_.data()) + e * hidden_, inputs[e], uint64_t(hidden_) * 4);
    auto params = [&](size_t role, uint32_t x_stride) {
        const auto& span = leases[0]->role(role);
        OperatorParams p;
        p.width = span.columns; p.rows = span.rows; p.tokens = 1; p.type = span.type;
        p.row_bytes = span.row_bytes; p.group = uint32_t(count); p.x_stride = x_stride;
        for (size_t e = 0; e < count; ++e) {
            const uint64_t at = slot_offset_[leases[e]->slot()] + leases[e]->role_offset(role);
            require(at <= UINT32_MAX, "expert shader offset overflow");
            p.offsets[e] = uint32_t(at);
        }
        return p;
    };
    std::vector<VulkanCompute::OperatorCall> calls;
    calls.reserve(4);
    calls.push_back({Operator::quant_rows, {buffer, &group_input_, &group_gate_, grid_}, params(0, hidden_)});
    calls.push_back({Operator::quant_rows, {buffer, &group_input_, &group_up_, grid_}, params(1, hidden_)});
    OperatorParams activation;
    activation.width = uint32_t(intermediate_ * count); activation.tokens = 1;
    calls.push_back({Operator::elementwise, {&group_gate_, &group_up_, &group_activation_, grid_}, activation});
    calls.push_back({Operator::quant_rows, {buffer, &group_activation_, &group_output_, grid_}, params(2, intermediate_)});
    gpu_.dispatch_batch(calls);
    const auto* out = static_cast<const float*>(group_output_.data());
    for (size_t e = 0; e < count; ++e) outputs[e] = out + e * hidden_;
    return true;
}

} // namespace ps5_native
