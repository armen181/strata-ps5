// SPDX-License-Identifier: MIT
#include "ps5_native/qwen4exp_session.hpp"
#include "ps5_native/expert_pack.hpp"
#include "ps5_native/range_server.hpp"
#include <chrono>
#include "ps5_native/memory_plan.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
// Per-matrix floor the dense ledger keeps for matrices not yet constructed.
constexpr uint64_t kDenseRowFloorBytes = 1u << 20;
class CountingSource final : public ReadSource {
public:
    CountingSource(std::unique_ptr<ReadSource> inner, std::shared_ptr<std::atomic<uint64_t>> bytes,
                   std::shared_ptr<std::atomic<uint64_t>> nanos)
        : inner_(std::move(inner)), bytes_(std::move(bytes)), nanos_(std::move(nanos)) {}
    const SourceInfo& info() const override { return inner_->info(); }
    void read_exact(uint64_t offset, size_t size, void* buffer) override {
        // Storage time is measured separately from the GPU counters so a
        // receipt can tell an SSD-bound phase from a dispatch-bound one.
        const auto started = std::chrono::steady_clock::now();
        inner_->read_exact(offset, size, buffer);
        nanos_->fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - started).count()),
                          std::memory_order_relaxed);
        bytes_->fetch_add(size, std::memory_order_relaxed);
    }
    void read_batch(ReadRequest* requests, size_t count) override {
        const auto started = std::chrono::steady_clock::now();
        inner_->read_batch(requests, count);
        nanos_->fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - started).count()),
                          std::memory_order_relaxed);
        size_t bytes = 0;
        for (size_t i = 0; i < count; ++i) bytes += requests[i].size;
        bytes_->fetch_add(bytes, std::memory_order_relaxed);
    }
    const char* batch_backend() const override { return inner_->batch_backend(); }
private:
    std::unique_ptr<ReadSource> inner_;
    std::shared_ptr<std::atomic<uint64_t>> bytes_;
    std::shared_ptr<std::atomic<uint64_t>> nanos_;
};

// Exception-safe guard for the executor limits the session changes during
// construction. A constructor that throws never runs the session destructor,
// so without this the executor keeps the planned GPU/dense limits: the probe
// showed a 512 MiB limit become 13.8 GB and a 32 MiB dense limit become 4 GiB
// after one rejected session. release() transfers ownership once the object is
// fully constructed, and the destructor then restores the limits as before.
class ExecutorLimitGuard {
public:
    explicit ExecutorLimitGuard(VulkanCompute& gpu) : gpu_(gpu) {}
    ~ExecutorLimitGuard() {
        if (dense_armed_) gpu_.set_dense_resident_limit(dense_previous_);
        if (dense_armed_) gpu_.set_dense_pending_allocations(0, 0);
        if (gpu_armed_) gpu_.set_allocation_limit(gpu_previous_);
    }
    void arm(uint64_t gpu_previous, uint64_t gpu_limit,
             uint64_t dense_previous, uint64_t dense_limit) {
        gpu_previous_ = gpu_previous;
        dense_previous_ = dense_previous;
        gpu_.set_allocation_limit(gpu_limit);
        gpu_armed_ = true;
        gpu_.set_dense_resident_limit(dense_limit);
        dense_armed_ = true;
    }
    void release() { gpu_armed_ = dense_armed_ = false; }
private:
    VulkanCompute& gpu_;
    uint64_t gpu_previous_ = 0, dense_previous_ = 0;
    bool gpu_armed_ = false, dense_armed_ = false;
};

// How many DenseCompute matrices the session will construct: the two head
// segments, three HC projections per trunk mixer (down/up/inject), two for the
// final mixer, the MoE shared-expert projections, and the sublayer projections
// of each attention family. The aggregate dense ledger uses this count to keep
// a minimum tile for every matrix that is still to come.
uint32_t count_dense_matrices(const strata::core::ModelGeometry& geometry, bool ple_enabled,
                              bool ple_on_layer0, bool head_first_segment_only) {
    uint32_t count = head_first_segment_only ? 1u : 2u;   // output head segments
    count += 2u;                                          // final HC mixer: down, up (final: no inject)
    for (int64_t layer = 0; layer < geometry.n_layers; ++layer) {
        count += 6u;                                      // HC attention + HC FFN: down/up/inject each
        if (strata::core::is_qsa_layer(geometry, layer))
            count += 6u;                                  // QSA: query/gate, k, v, iq, ik, out
        else {
            count += 5u;                                  // GDN: qkv, z, alpha, beta, out
            if (ple_enabled && ple_on_layer0 && layer == 0) count += 2u;   // PLE: key, value
        }
        count += 4u;                                      // MoE: router, gate, up, down (shared)
    }
    return count;
}
} // namespace
namespace {

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

float half_to_float(uint16_t bits) {
    const uint32_t sign = uint32_t(bits & 0x8000) << 16;
    uint32_t exponent = (bits >> 10) & 31;
    uint32_t mantissa = bits & 1023;
    uint32_t out;
    if (exponent == 0) {
        if (mantissa == 0) {
            out = sign;
        } else {
            exponent = 127 - 15 + 1;
            while ((mantissa & 1024) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 1023;
            out = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        out = sign | 0x7f800000u | (mantissa << 13);
    } else {
        out = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float value;
    std::memcpy(&value, &out, 4);
    return value;
}

uint16_t half_bits(const uint8_t* p) {
    return uint16_t(p[0]) | uint16_t(p[1]) << 8;
}

// The row dequantizers the two large tables need. They mirror the shader's
// weight() cases so a gathered row and a streamed matrix agree bit for bit.
void dequant_row(uint32_t type, uint32_t columns, const uint8_t* raw, float* out) {
    switch (type) {
        case 0: // F32
            std::memcpy(out, raw, size_t(columns) * 4);
            return;
        case 1: // F16
            for (uint32_t i = 0; i < columns; ++i) out[i] = half_to_float(half_bits(raw + 2 * i));
            return;
        case 30: { // BF16
            for (uint32_t i = 0; i < columns; ++i) {
                const uint32_t bits = uint32_t(half_bits(raw + 2 * i)) << 16;
                std::memcpy(out + i, &bits, 4);
            }
            return;
        }
        case 8: { // Q8_0: 32 values in 34 bytes
            for (uint32_t i = 0; i < columns; ++i) {
                const uint8_t* b = raw + (i / 32) * 34;
                int code = int(b[2 + (i & 31)]);
                if (code >= 128) code -= 256;
                out[i] = half_to_float(half_bits(b)) * float(code);
            }
            return;
        }
        case 20: { // IQ4_NL: 32 values in 18 bytes
            static const int values[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                           1, 13, 25, 38, 53, 69, 89, 113};
            for (uint32_t i = 0; i < columns; ++i) {
                const uint8_t* b = raw + (i / 32) * 18;
                const uint32_t j = i & 31;
                const uint32_t q = (b[2 + (j & 15)] >> (4 * (j / 16))) & 15;
                out[i] = half_to_float(half_bits(b)) * float(values[q]);
            }
            return;
        }
        case 23: { // IQ4_XS: 256 values in 136 bytes
            static const int values[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                           1, 13, 25, 38, 53, 69, 89, 113};
            for (uint32_t i = 0; i < columns; ++i) {
                const uint8_t* b = raw + (i / 256) * 136;
                const uint32_t j = i & 255, group = j / 32;
                const int scale =
                    int(((b[4 + group / 2] >> (4 * (group & 1))) & 15) |
                        (((half_bits(b + 2) >> (2 * group)) & 3) << 4)) -
                    32;
                const uint32_t code = (b[8 + 16 * group + (j & 15)] >> (4 * ((j / 16) & 1))) & 15;
                out[i] = half_to_float(half_bits(b)) * float(scale) * float(values[code]);
            }
            return;
        }
        default:
            throw std::runtime_error("unsupported token embedding row type");
    }
}

std::vector<uint32_t> ple_layers(const strata::GgufFile& meta) {
    std::vector<uint32_t> result;
    const strata::MetaValue* value = meta.get("qwen4exp.ple.layers");
    if (!value) return result;
    require(value->type == strata::MetaType::ARRAY && value->count <= value->items.size(),
            "PLE layer list is incomplete");
    for (uint64_t i = 0; i < value->count; ++i) result.push_back(uint32_t(value->items[size_t(i)].u));
    return result;
}

} // namespace

Qwen4ExpSession::Qwen4ExpSession(VulkanCompute& gpu, const std::string& any_shard)
    : Qwen4ExpSession(gpu, any_shard, Config{}) {}

Qwen4ExpSession::Qwen4ExpSession(VulkanCompute& gpu, const std::string& any_shard, const Config& config)
    : model_path_(any_shard), gpu_(gpu), max_tokens_(std::max(config.max_tokens, 1u)) {
    require(config.max_tokens >= 1 && config.max_tokens <= 32, "invalid session token window");
    require(config.context_tokens >= 16 && config.context_tokens <= 131072,
            "invalid session context length");
    Config effective = config;
    // The plan, the QSA state and the engine's admission check all use this
    // value. Defaulting the member to the loader default silently truncated a
    // caller that asked for a different context.
    context_ = config.context_tokens;
    // Restores the executor policy if any later constructor step throws.
    ExecutorLimitGuard limit_guard(gpu);
#ifdef STRATA_PS5_NATIVE_TARGET
    model_ = std::make_unique<strata::GgufModel>(strata::GgufModel::open(any_shard, 16U << 20));
#else
    model_ = std::make_unique<strata::GgufModel>(strata::GgufModel::open(any_shard));
#endif
    if (config.strict_geometry) {
        const std::string architecture = strata::check_engine_architecture(model_->meta());
        if (!architecture.empty()) throw std::runtime_error(architecture);
    }
    const std::string geometry_error = strata::read_geometry(model_->meta(), geometry_);
    if (!geometry_error.empty()) throw std::runtime_error(geometry_error);
    hidden_ = uint32_t(geometry_.n_embd);
    streams_ = uint32_t(geometry_.hc);
    vocabulary_ = uint32_t(geometry_.n_vocab);
    layer_count_ = uint32_t(geometry_.n_layers);
    require(hidden_ && streams_ >= 2 && vocabulary_ && layer_count_, "invalid session geometry");

    const ExpertSpan head_span = dense_matrix_span(*model_, "output.weight");
    require(head_span.columns == hidden_ && head_span.rows == vocabulary_,
            "output head shape mismatch");

    // PLE geometry is cheap metadata; read it before the memory plan so the
    // optional GPU recurrence buffers are charged with the real PLE shape.
    const auto ple_list = ple_layers(model_->meta());
    const auto ple_meta = [&](const char* key, uint32_t fallback) {
        const strata::MetaValue* value = model_->meta().get(key);
        return value && value->is_num() ? uint32_t(value->u) : fallback;
    };
    const uint32_t ple_kernel = ple_meta("qwen4exp.ple.conv_kernel", 4);
    const uint32_t ple_ngram = ple_meta("qwen4exp.ple.ngram_size", 3);
    const uint32_t ple_count = uint32_t(ple_list.size());
    const bool ple_on_layer0 = !ple_list.empty() && ple_list.front() == 0;

    if (config.use_memory_plan) {
        // Derive the plan from the loaded model, not a fixed 12/36 split. The
        // actual QSA state footprint is supplied once the first QSA layer is
        // loaded; until then the default QSA geometry at 32K is conservative.
        MemoryPlanGeometry plan_geometry;
        plan_geometry.context_tokens = config.context_tokens;
        plan_geometry.prefill_window = max_tokens_;
        plan_geometry.reserve_bytes = config.memory_reserve;
        if (config.expert_stage_request) {
            size_t slot_bytes = 0;
            for (const auto& layer : expert_layers(*model_)) slot_bytes = std::max(slot_bytes, expert_stage_bytes(layer));
            plan_geometry.expert_stage_request = config.expert_stage_request;
            plan_geometry.expert_slot_bytes = slot_bytes;
        }
        plan_geometry.gpu_qsa_attention = config.gpu_qsa_attention;
        plan_geometry.gpu_qsa_scores = config.gpu_qsa_scores;
        plan_geometry.gpu_qsa_norm = config.gpu_qsa_norm;
        plan_geometry.gpu_qsa_pool = config.gpu_qsa_pool;
        plan_geometry.gpu_qsa_select = config.gpu_qsa_select;
        plan_geometry.gpu_hc = config.gpu_hc;
        plan_geometry.gpu_ple = config.gpu_ple;
        plan_geometry.ple_layers = uint32_t(ple_count);
        plan_geometry.ple_kernel = ple_kernel;
        plan_geometry.ple_ngram = ple_ngram;
        plan_geometry.layers = layer_count_;
        plan_geometry.hidden = hidden_;
        plan_geometry.streams = streams_;
        plan_geometry.vocabulary = vocabulary_;
        plan_geometry.head_bytes = head_span.bytes;
        // Match the loader's QSA geometry so the state reservation is the same
        // number the QsaState constructor will enforce.
        QsaConfig qsa_plan;
        qsa_plan.heads = uint32_t(geometry_.n_head);
        qsa_plan.kv_heads = uint32_t(geometry_.n_head_kv);
        qsa_plan.dimension = uint32_t(geometry_.head_dim);
        qsa_plan.index_heads = uint32_t(geometry_.idx_q_heads);
        qsa_plan.index_dimension = uint32_t(geometry_.idx_key_dim);
        qsa_plan.rotated = uint32_t(geometry_.n_rot);
        qsa_plan.block = uint32_t(geometry_.idx_block);
        qsa_plan.top_k = uint32_t(geometry_.idx_top_k);
        qsa_plan.context = config.context_tokens;
        plan_geometry.qsa_state_per_layer = qsa_state_buffer_bytes(qsa_plan);
        // Also carry the geometry fields themselves, so the GPU-stage estimates
        // and the GDN state term use the loaded model rather than defaults.
        plan_geometry.qsa_heads = qsa_plan.heads;
        plan_geometry.qsa_kv_heads = qsa_plan.kv_heads;
        plan_geometry.qsa_head_dim = qsa_plan.dimension;
        plan_geometry.qsa_index_heads = qsa_plan.index_heads;
        plan_geometry.qsa_index_dim = qsa_plan.index_dimension;
        plan_geometry.qsa_block = qsa_plan.block;
        plan_geometry.gdn_key_heads = uint32_t(geometry_.ssm_k_heads);
        plan_geometry.gdn_value_heads = uint32_t(geometry_.ssm_v_heads);
        plan_geometry.gdn_state_size = uint32_t(geometry_.ssm_state_size);
        plan_geometry.gdn_conv_kernel = uint32_t(geometry_.ssm_d_conv);
        plan_geometry.qsa_layers = 0;
        for (int64_t layer = 0; layer < geometry_.n_layers; ++layer) {
            if (strata::core::is_qsa_layer(geometry_, layer)) ++plan_geometry.qsa_layers;
        }
        plan_geometry.gdn_layers = plan_geometry.layers - plan_geometry.qsa_layers;
        plan_ = make_memory_plan(plan_geometry);
        planned_required_bytes_ = plan_.required_bytes;
        // Enforce the plan before the first executor allocates. This is the
        // hard bound on tracked Vulkan allocations, not a post-hoc report.
        previous_gpu_limit_ = gpu_.memory_stats().limit_bytes;
        previous_dense_limit_ = gpu_.memory_stats().dense_limit_bytes;
        limit_guard.arm(previous_gpu_limit_, plan_.gpu_limit_bytes,
                        previous_dense_limit_, plan_.dense_resident_bytes);
        // Every dense matrix still to be constructed must be able to reserve at
        // least one row; the ledger keeps that floor for each of them. The floor
        // is a small row-sized amount, not the whole per-matrix tile: holding a
        // full 16 MiB tile back for each of the ~740 matrices exceeds the 4 GiB
        // budget, so every grant was clamped to one tile and the 169 MB head
        // segments (built first) were streamed from storage on every token.
        // Console receipt p01 (build 566b3c61): 338 MB of head reads per token.
        gpu_.set_dense_pending_allocations(
            count_dense_matrices(geometry_, ple_count != 0, ple_on_layer0, /*head_first_segment_only=*/false),
            std::min<uint64_t>(plan_.dense_tile_bytes, kDenseRowFloorBytes));
        limit_set_ = true;
        dense_limit_set_ = true;
        effective.matrix_budget = size_t(plan_.dense_tile_bytes);
        effective.head_budget = size_t(plan_.head_budget);
        effective.qsa_state_budget = size_t(plan_.qsa_state_budget);
        effective.ple_state_budget = size_t(plan_.ple_state_budget);
        effective.expert_stage_budget = size_t(plan_.expert_stage_budget);
        effective.expert_slots = plan_.expert_slots;
        effective.expert_cache_slots = plan_.expert_slots >= 4 ? plan_.expert_slots - 2 : 0;
        // R04: the persistent budget is the plan's staging figure, expressed in
        // bytes as well as slots. The base cache (persistent entries) is what
        // the entry count allows; a caller that sets an explicit byte budget
        // (expert_cache_mib) narrows it further.
        if (!effective.expert_cache_bytes && plan_.staging_bytes)
            effective.expert_cache_bytes = size_t(plan_.staging_bytes);
    }

    // R03: enumerate every dense matrix before allocating any of them, then
    // settle residency for the whole model at once. Constructor order can no
    // longer decide which weights stay resident.
    for (size_t i = 0; i < model_->size(); ++i) {
        auto source = open_read_only_file(model_->shard(i).path());
        sources_.push_back(std::make_shared<CountingSource>(std::move(source), read_bytes_,
                                                            read_nanos_));
    }

    // R03: enumerate and settle the whole inventory before the first dense
    // allocation, so residency is chosen for the model rather than for whatever
    // the constructor happens to reach first.
    dense_inventory_ = enumerate_dense_matrices(*model_);
    if (effective.planned_dense_residency) {
        plan_dense_placement(dense_inventory_, plan_.dense_resident_bytes, plan_.dense_tile_bytes,
                             plan_.head_budget);
        gpu_.set_dense_placement(&dense_inventory_, &dense_placement_);
    }

    // The output head is a priority resident and the plan admits it as a whole.
    // Two bounded segments keep each buffer below the 256 MiB guard, so the
    // segments share the plan key and log under their own names.
    {
        const uint32_t rows = uint32_t(head_span.rows);
        const uint32_t first_rows = std::max(1u, rows / 2);
        const uint32_t second_rows = rows - first_rows;
        ExpertSpan first = head_span;
        first.rows = first_rows;
        first.bytes = uint64_t(first_rows) * head_span.row_bytes;
        ExpertSpan second = head_span;
        second.offset = head_span.offset + uint64_t(first_rows) * head_span.row_bytes;
        second.rows = second_rows;
        second.bytes = uint64_t(second_rows) * head_span.row_bytes;
        DensePlacement head_placement;
        if (effective.planned_dense_residency) {
            head_placement.plan = &dense_inventory_;
            head_placement.log = &dense_placement_;
            head_placement.name = "output.weight";
            head_placement.category = "head";
        }
        head_placement.log_name = "output.weight#segment0";
        heads_.push_back(std::make_unique<DenseCompute>(gpu, first, sources_[head_span.shard],
                                                        effective.head_budget, 1, head_placement));
        if (second_rows) {
            head_placement.log_name = "output.weight#segment1";
            heads_.push_back(std::make_unique<DenseCompute>(gpu, second, sources_[head_span.shard],
                                                            effective.head_budget, 1, head_placement));
        }
    }

    const auto experts = expert_layers(*model_);
    ExpertStreamConfig expert_config;
    if (!config.expert_pack.empty()) {
        const auto layout = expert_pack_layout(experts);
        bool pack_ready = expert_pack_valid(config.expert_pack, layout);
        if (config.log) {
            // The exact layer table, so a pack can also be built outside the
            // title (its /data view may not have room for it).
            config.log("expert pack layout: signature " + std::to_string(layout.signature) + " bytes " +
                       std::to_string(layout.file_bytes));
            for (size_t l = 0; l < experts.size(); ++l) {
                std::string line = "expert pack layer " + std::to_string(l) + " experts " +
                                   std::to_string(experts[l].experts);
                for (const auto& r : experts[l].roles)
                    line += " | " + std::to_string(r.shard) + " " + std::to_string(r.offset) + " " +
                            std::to_string(r.bytes) + " " + std::to_string(r.type) + " " + std::to_string(r.columns) +
                            " " + std::to_string(r.rows) + " " + std::to_string(r.row_bytes) + " " +
                            std::to_string(r.expert_stride());
                config.log(line);
            }
        }
        if (!pack_ready && !config.expert_pack_build && config.log)
            config.log("expert pack: " + config.expert_pack + " is missing or stale; using role reads "
                       "(build it with build-pack.elf, or set expert_pack_build = 1)");
        if (!pack_ready && config.expert_pack_build) try {
            if (config.log) config.log("expert pack: building " + config.expert_pack + " (" +
                                       std::to_string(layout.file_bytes) + " bytes)");
            const auto started = std::chrono::steady_clock::now();
            int last = -1;
            build_expert_pack(config.expert_pack, experts, sources_, layout, [&](uint64_t done, uint64_t total) {
                const int percent = int(100 * done / std::max<uint64_t>(total, 1));
                if (config.log && percent / 5 != last / 5) {
                    last = percent;
                    config.log("expert pack: " + std::to_string(percent) + "% after " +
                               std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                                            started).count()) + " s");
                }
            });
            pack_ready = expert_pack_valid(config.expert_pack, layout);
            if (!pack_ready && config.log) config.log("expert pack: built file did not validate");
        } catch (const std::exception& error) {
            // A pack is an optimization: without it the experts are read from
            // the model as before.
            if (config.log) config.log(std::string("expert pack: build failed, using role reads: ") + error.what());
        }
        if (pack_ready) {
            expert_config.pack = std::make_shared<CountingSource>(open_read_only_file(config.expert_pack),
                                                                  read_bytes_, read_nanos_);
            expert_config.pack_offsets = layout.offset;
            expert_config.pack_strides = layout.stride;
            expert_pack_ = config.expert_pack;
            if (config.log) config.log("expert pack: reading experts from " + config.expert_pack);
            if (!config.expert_pack2.empty()) {
                // A comma-separated list of more copies: the first is worker 1's,
                // the next worker 2's, ... Each must have the first pack's layout
                // and signature, or it is skipped.
                std::vector<std::string> paths;
                size_t from = 0;
                while (from <= config.expert_pack2.size()) {
                    const size_t comma = config.expert_pack2.find(',', from);
                    const std::string path = config.expert_pack2.substr(
                        from, comma == std::string::npos ? std::string::npos : comma - from);
                    if (!path.empty()) paths.push_back(path);
                    if (comma == std::string::npos) break;
                    from = comma + 1;
                }
                for (const auto& path : paths) {
                    if (!expert_pack_valid(path, layout)) {
                        if (config.log) config.log("expert pack: " + path + " is missing or stale; skipped");
                        continue;
                    }
                    auto source = std::make_shared<CountingSource>(open_read_only_file(path), read_bytes_, read_nanos_);
                    if (!expert_config.pack2) expert_config.pack2 = source;
                    else expert_config.extra_packs.push_back(source);
                    if (config.log) config.log("expert pack: another reader from " + path);
                }
            } else if (!config.expert_pack_remote.empty()) {
                const auto colon = config.expert_pack_remote.rfind(':');
                try {
                    require(colon != std::string::npos, "expert_pack_remote must be host:port");
                    const std::string host = config.expert_pack_remote.substr(0, colon);
                    const uint16_t port = uint16_t(std::stoul(config.expert_pack_remote.substr(colon + 1)));
                    std::shared_ptr<ReadSource> remote = open_range_source(host, port, layout.file_bytes);
                    std::shared_ptr<ReadSource> local = open_read_only_file(config.expert_pack);
                    expert_config.pack2 = std::make_shared<CountingSource>(
                        with_fallback(remote, local, config.log), read_bytes_, read_nanos_);
                    if (config.log) config.log("expert pack: second reader via " + config.expert_pack_remote);
                } catch (const std::exception& error) {
                    if (config.log) config.log(std::string("expert pack: no remote reader: ") + error.what());
                }
            }
        }
    }
    expert_config.slots = effective.expert_slots;
    expert_config.proportional_classes = config.expert_slot_classes_proportional;
    expert_config.cache_slots = effective.expert_cache_slots;
    expert_config.workers = effective.expert_workers;
    expert_config.batch_requests = effective.expert_batch_requests;
    if (config.expert_predict) { expert_config.predict_ahead = 1; expert_config.predict_evict = true; }
    expert_config.max_stage_bytes = effective.expert_stage_budget;
    expert_config.cache_bytes = effective.expert_cache_bytes;
    // The partitioned policy needs at least one cache entry per layer. If the
    // plan cannot afford that, fall back to the global LRU rather than failing
    // admission; the cache then simply behaves as before.
    expert_config.layer_partitioned = effective.expert_cache_layer_partitioned &&
                                      effective.expert_cache_slots >= layer_count_;
    expert_cache_slots_ = uint32_t(expert_config.cache_slots);
    experts_ = std::make_unique<ExpertCompute>(gpu, experts, sources_, max_tokens_, expert_config);

    if (config.cpu_workers) {
        require(config.cpu_workers <= 15, "cpu_workers is bounded to 15");
        cpu_pool_ = std::make_unique<TaskPool>(config.cpu_workers);
    }
    hc_attn_.resize(size_t(geometry_.n_layers));
    hc_ffn_.resize(size_t(geometry_.n_layers));
    gdn_.resize(size_t(geometry_.n_layers));
    qsa_.resize(size_t(geometry_.n_layers));
    moe_.resize(size_t(geometry_.n_layers));
    ple_.resize(size_t(geometry_.n_layers));

    for (int64_t layer = 0; layer < geometry_.n_layers; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        hc_attn_[size_t(layer)] = std::make_unique<HcCompute>(
            gpu, load_hc_weights(*model_, prefix + "hc_attn"), sources_, effective.matrix_budget, max_tokens_,
            1e-6f, config.gpu_hc);
        hc_ffn_[size_t(layer)] = std::make_unique<HcCompute>(
            gpu, load_hc_weights(*model_, prefix + "hc_ffn"), sources_, effective.matrix_budget, max_tokens_,
            1e-6f, config.gpu_hc);
        if (strata::core::is_qsa_layer(geometry_, layer)) {
            auto qsa_weights = load_qsa_layer_weights(*model_, uint32_t(layer));
            // The configured context, not the loader default, governs both the
            // QsaState budget and the admission check below.
            qsa_weights.config.context = config.context_tokens;
            context_ = qsa_weights.config.context;
            qsa_[size_t(layer)] = std::make_unique<QsaLayerCompute>(
                gpu, std::move(qsa_weights), sources_, effective.matrix_budget, effective.qsa_state_budget,
                max_tokens_, config.gpu_qsa_attention, config.gpu_qsa_scores, config.gpu_qsa_norm,
                config.gpu_qsa_pool, config.gpu_qsa_select);
            if (cpu_pool_) qsa_[size_t(layer)]->set_pool(cpu_pool_.get());
        } else {
            gdn_[size_t(layer)] = std::make_unique<GdnLayerCompute>(
                gpu, load_gdn_layer_weights(*model_, uint32_t(layer)), sources_,
                effective.matrix_budget, max_tokens_);
        }
        moe_[size_t(layer)] = std::make_unique<MoeCompute>(
            gpu, *experts_, uint32_t(layer), load_moe_weights(*model_, uint32_t(layer)),
            sources_, effective.matrix_budget, max_tokens_);
        if (config.route_tail_rank || config.route_entry_cap) {
            ApproximateRouteConfig approximate;
            approximate.tail_rank = config.route_tail_rank;
            approximate.entry_cap = config.route_entry_cap;
            approximate.rank_fold = config.route_rank_fold;
            moe_[size_t(layer)]->set_approximate_routes(approximate);
        }
        moe_[size_t(layer)]->set_group_experts(config.expert_group || config.expert_predict);
        if (std::find(ple_list.begin(), ple_list.end(), uint32_t(layer)) != ple_list.end()) {
            ple_[size_t(layer)] = std::make_unique<PleLayerCompute>(
                gpu, load_ple_weights(*model_, uint32_t(layer)), sources_,
                effective.matrix_budget, effective.ple_state_budget, max_tokens_, true, config.gpu_ple);
        }
    }

    if (config.expert_predict)
        for (size_t layer = 0; layer + 1 < moe_.size(); ++layer)
            moe_[layer]->set_predict_next(moe_[layer + 1].get(), config.expert_predict);
    if (config.expert_predict)
        for (size_t layer = 1; layer < moe_.size(); ++layer) moe_[layer]->set_prediction_target(true);
    hc_head_ = std::make_unique<HcCompute>(
        gpu, load_hc_weights(*model_, "output_hc"), sources_, effective.matrix_budget, 1, 1e-6f, config.gpu_hc);
    if (cpu_pool_) {
        for (auto& hc : hc_attn_) if (hc) hc->set_pool(cpu_pool_.get());
        for (auto& hc : hc_ffn_) if (hc) hc->set_pool(cpu_pool_.get());
        hc_head_->set_pool(cpu_pool_.get());
    }
    embedding_ = dense_matrix_span(*model_, "token_embd.weight");
    require(embedding_.columns == hidden_ && embedding_.rows == vocabulary_,
            "token embedding shape mismatch");

    embedded_.resize(size_t(hidden_) * max_tokens_);
    residual_.resize(size_t(hidden_) * streams_ * max_tokens_);
    if (config.prefill_layer_major_tokens > max_tokens_) {
        require(config.prefill_layer_major_tokens <= 4096, "layer-major prefill chunk is bounded to 4096 tokens");
        layer_major_tokens_ = config.prefill_layer_major_tokens;
    }
    mixed_.resize(size_t(hidden_) * max_tokens_);
    logits_.resize(vocabulary_);
    raw_row_.resize(embedding_.row_bytes);
    // Persistent CPU-side reservation that the plan estimated. QSA state is a
    // large explicit allocation and is added from its real buffer footprint.
    uint64_t cpu = uint64_t(embedded_.capacity() + residual_.capacity() + mixed_.capacity() + logits_.capacity()) * 4 +
                   raw_row_.capacity();
    for (const auto& layer : qsa_) if (layer) cpu += layer->state().buffer_bytes();
    cpu_reserved_bytes_ = cpu;
    // Ownership of the changed executor limits transfers to the fully
    // constructed session; only its destructor restores them from here on.
    limit_guard.release();
}

Qwen4ExpSession::~Qwen4ExpSession() {
    // The projections were built under this plan; drop the executor's pointers
    // before the plan and the log are destroyed.
    gpu_.set_dense_placement(nullptr, nullptr);
    if (dense_limit_set_) gpu_.set_dense_resident_limit(previous_dense_limit_);
    if (dense_limit_set_) gpu_.set_dense_pending_allocations(0, 0);
    if (limit_set_) gpu_.set_allocation_limit(previous_gpu_limit_);
}

uint64_t Qwen4ExpSession::checkpoint_bytes() const {
    // Size of one snapshot of THIS sequence, computed from the same components
    // checkpoint() copies. The QSA term is the active prefix (cells, pooled rows
    // of complete blocks, the incomplete block and its spare), not the whole
    // configured context, so a checkpoint of a short prompt is small. The header
    // allowance covers the token vector's framing.
    constexpr uint64_t kHeader = 8 * 4 + 8 * 2 + 4 * 3;
    uint64_t bytes = uint64_t(committed_.capacity()) * sizeof(int32_t) + kHeader;
    bytes += uint64_t(residual_.size()) * 4;
    bytes += uint64_t(logits_.size()) * 4;
    for (const auto& layer : qsa_) if (layer) bytes += layer->state().snapshot_bytes();
    for (const auto& layer : gdn_) if (layer) bytes += layer->checkpoint_bytes();
    for (const auto& layer : ple_) if (layer) bytes += layer->checkpoint_bytes();
    return bytes;
}

VulkanMemoryStats Qwen4ExpSession::gpu_memory_stats() const {
    return gpu_.memory_stats();
}

ExpertCacheStats Qwen4ExpSession::expert_cache_stats() const {
    return experts_ ? experts_->stream().cache_stats() : ExpertCacheStats{};
}

std::string Qwen4ExpSession::route_policy_label() const {
    for (const auto& layer : moe_)
        if (layer) return layer->approximate_routes().label();
    return "full";
}

uint64_t Qwen4ExpSession::route_approximate_dropped() const {
    uint64_t total = 0;
    for (const auto& layer : moe_) if (layer) total += layer->approximate_dropped();
    return total;
}

uint64_t Qwen4ExpSession::route_tail_skipped() const {
    uint64_t total = 0;
    for (const auto& layer : moe_) if (layer) total += layer->tail_skipped();
    return total;
}

void Qwen4ExpSession::attach_profile(Profile* profile) {
    profile_ = profile;
    if (experts_) experts_->set_profile(profile);
}

// One layer for one window of rows, as in evaluate_trunk. Times each stage.
void Qwen4ExpSession::run_window_layer(size_t layer, const int32_t* tokens, float* r, uint32_t nt) {
    using clock = std::chrono::steady_clock;
    const auto secs = [](clock::time_point a) { return std::chrono::duration<double>(clock::now() - a).count(); };
    const size_t token_residual = size_t(hidden_) * streams_;
    auto mark = clock::now();
    if (ple_[layer]) {
        const float* next = ple_[layer]->evaluate(tokens, r, nt);
        std::memcpy(r, next, token_residual * nt * 4);
        stage_s_[0] += secs(mark); mark = clock::now();
    }
    const float* attention_input = hc_attn_[layer]->read(r, nt);
    stage_s_[1] += secs(mark); mark = clock::now();
    const float* attention = qsa_[layer] ? qsa_[layer]->evaluate(attention_input, nt)
                                         : gdn_[layer]->evaluate(attention_input, nt);
    stage_s_[qsa_[layer] ? 2 : 3] += secs(mark); mark = clock::now();
    hc_attn_[layer]->write(r, attention, r, nt);
    const float* ffn_input = hc_ffn_[layer]->read(r, nt);
    stage_s_[1] += secs(mark); mark = clock::now();
    const float* ffn = moe_[layer]->evaluate(ffn_input, nt);
    stage_s_[4] += secs(mark); mark = clock::now();
    hc_ffn_[layer]->write(r, ffn, r, nt);
    stage_s_[1] += secs(mark);
}

void Qwen4ExpSession::emit_stage_profile() {
    double moe[MoeCompute::stages] = {0, 0, 0, 0, 0};
    for (auto& layer : moe_) if (layer) layer->take_stage_seconds(moe);
    if (profile_ && profile_->enabled()) {
        static const char* names[] = {"trunk.ple_s", "trunk.hc_s", "trunk.qsa_s", "trunk.gdn_s", "trunk.moe_s"};
        static const char* moe_names[] = {"moe.router_s", "moe.shared_s", "moe.wait_s", "moe.experts_s", "moe.cpu_s"};
        for (int i = 0; i < 5; ++i) if (stage_s_[i] > 0) profile_->interval(names[i], stage_s_[i]);
        for (int i = 0; i < MoeCompute::stages; ++i) if (moe[i] > 0) profile_->interval(moe_names[i], moe[i]);
    }
    for (double& s : stage_s_) s = 0;
}

void Qwen4ExpSession::set_route_phase(uint32_t phase) {
    if (experts_) experts_->stream().set_route_phase(phase);
    for (auto& layer : moe_) if (layer) layer->set_route_phase(phase);
}

uint64_t Qwen4ExpSession::model_read_bytes() const {
    return read_bytes_->load(std::memory_order_relaxed);
}

uint64_t Qwen4ExpSession::model_read_nanos() const {
    return read_nanos_->load(std::memory_order_relaxed);
}

void Qwen4ExpSession::reset() {
    last_window_tokens_ = 0;
    valid_ = true;
    logits_valid_ = false;
    last_hidden_valid_ = false;
    position_ = 0;
    committed_.clear();
    ++epoch_;
    for (auto& layer : gdn_) if (layer) layer->reset();
    for (auto& layer : qsa_) if (layer) layer->reset(0);
    for (auto& layer : ple_) if (layer) layer->reset();
}

void Qwen4ExpSession::gather_embedding(int32_t token, float* out) {
    require(token >= 0 && uint32_t(token) < vocabulary_, "token ID outside the vocabulary");
    require(embedding_.shard < sources_.size(), "token embedding source missing");
    sources_[embedding_.shard]->read_exact(
        embedding_.offset + uint64_t(token) * embedding_.row_bytes,
        embedding_.row_bytes, raw_row_.data());
    dequant_row(embedding_.type, embedding_.columns, raw_row_.data(), out);
}

void Qwen4ExpSession::evaluate_trunk(const int32_t* tokens, uint32_t count) {
    require(valid_, "session requires reset after a failed evaluation");
    require(tokens && count, "invalid session token count");
    require(uint64_t(position_) + count <= context_, "session position exceeds context");
    for (uint32_t i = 0; i < count; ++i)
        require(tokens[i] >= 0 && uint32_t(tokens[i]) < vocabulary_, "token ID outside the vocabulary");
    logits_valid_ = false;
    last_hidden_valid_ = false;
    if (layer_major_tokens_ && count > max_tokens_) {
        try {
            for (uint32_t base = 0; base < count; base += layer_major_tokens_)
                evaluate_layer_major(tokens + base, std::min(layer_major_tokens_, count - base));
        } catch (...) {
            valid_ = false;
            throw;
        }
        position_ += count;
        committed_.insert(committed_.end(), tokens, tokens + count);
        last_hidden_valid_ = true;
        return;
    }
    try {
    for (uint32_t base = 0; base < count; base += max_tokens_) {
        const uint32_t nt = std::min(max_tokens_, count - base);
        const int32_t* window = tokens + base;
        for (uint32_t t = 0; t < nt; ++t)
            gather_embedding(window[t], embedded_.data() + size_t(t) * hidden_);
        const size_t token_residual = size_t(hidden_) * streams_;
        for (uint32_t t = 0; t < nt; ++t)
            for (uint32_t stream = 0; stream < streams_; ++stream)
                std::memcpy(residual_.data() + size_t(t) * token_residual + size_t(stream) * hidden_,
                            embedded_.data() + size_t(t) * hidden_, size_t(hidden_) * 4);

        for (size_t layer = 0; layer < hc_attn_.size(); ++layer)
            run_window_layer(layer, window, residual_.data(), nt);
        last_window_tokens_ = nt;
    }
    emit_stage_profile();
    position_ += count;
    committed_.insert(committed_.end(), tokens, tokens + count);
    last_hidden_valid_ = true;
    } catch (...) {
        // A failure can leave only part of the trunk advanced. The next
        // evaluation must not continue from that mixed state.
        valid_ = false;
        throw;
    }
}

void Qwen4ExpSession::evaluate_layer_major(const int32_t* tokens, uint32_t count) {
    const size_t token_residual = size_t(hidden_) * streams_;
    if (major_residual_.size() < token_residual * count) major_residual_.resize(token_residual * count);
    float* all = major_residual_.data();
    for (uint32_t t = 0; t < count; ++t) {
        gather_embedding(tokens[t], embedded_.data());
        for (uint32_t stream = 0; stream < streams_; ++stream)
            std::memcpy(all + size_t(t) * token_residual + size_t(stream) * hidden_, embedded_.data(),
                        size_t(hidden_) * 4);
    }
    // Same per-window body as evaluate_trunk, in layer-major order. Each layer
    // module keeps its own position and state, so window w of layer L sees the
    // same input and the same earlier windows as in window-major order.
    for (size_t layer = 0; layer < hc_attn_.size(); ++layer) {
        for (uint32_t base = 0; base < count; base += max_tokens_) {
            const uint32_t nt = std::min(max_tokens_, count - base);
            run_window_layer(layer, tokens + base, all + size_t(base) * token_residual, nt);
        }
    }
    emit_stage_profile();
    // The last window's rows are what evaluate_trunk leaves in residual_.
    const uint32_t last_base = ((count - 1) / max_tokens_) * max_tokens_;
    const uint32_t last = count - last_base;
    std::memcpy(residual_.data(), all + size_t(last_base) * token_residual, token_residual * last * 4);
    last_window_tokens_ = last;
}

const float* Qwen4ExpSession::evaluate_logits_at(uint32_t index) {
    require(valid_, "session requires reset after a failed evaluation");
    require(last_window_tokens_ > 0 && index < last_window_tokens_, "no trunk position to project");
    const size_t token_residual = size_t(hidden_) * streams_;
    const float* position = residual_.data() + size_t(index) * token_residual;
    logits_valid_ = false;
    const float* final_hidden = hc_head_->read(position, 1);
    size_t offset = 0;
    for (auto& head : heads_) {
        const float* part = head->evaluate(final_hidden, 1);
        std::memcpy(logits_.data() + offset, part, size_t(head->rows()) * 4);
        offset += size_t(head->rows());
    }
    require(offset == logits_.size(), "output head segments do not cover the vocabulary");
    ++head_evaluations_;
    logits_valid_ = true;
    return logits_.data();
}

const float* Qwen4ExpSession::evaluate_last_logits() {
    require(last_window_tokens_ > 0, "no trunk position to project");
    return evaluate_logits_at(last_window_tokens_ - 1);
}

const float* Qwen4ExpSession::last_residuals() const {
    require(last_window_tokens_ > 0, "no trunk window to read");
    return residual_.data();
}

const float* Qwen4ExpSession::evaluate(const int32_t* tokens, uint32_t count) {
    evaluate_trunk(tokens, count);
    return evaluate_last_logits();
}

void Qwen4ExpSession::embed_token(int32_t token, float* out) {
    require(out, "missing embedding output");
    gather_embedding(token, out);
}

void Qwen4ExpSession::project_head(const float* final_hidden, float* logits_out) {
    require(final_hidden && logits_out, "missing head input/output");
    // Every head segment over one already-mixed [hidden] vector, exactly as
    // evaluate_logits_at projects its final position, into a caller-supplied
    // buffer. The draft layer has its own final hyper-connection mixer, so the
    // trunk's is deliberately not run here.
    size_t offset = 0;
    for (auto& head : heads_) {
        const float* part = head->evaluate(final_hidden, 1);
        std::memcpy(logits_out + offset, part, size_t(head->rows()) * 4);
        offset += size_t(head->rows());
    }
    require(offset == vocabulary_, "output head segments do not cover the vocabulary");
}

QsaConfig Qwen4ExpSession::attention_config() const {
    // Taken from a loaded QSA layer, so the draft layer and the trunk cannot
    // disagree about heads, widths, pooling block, top-k, RoPE or scale.
    for (const auto& layer : qsa_)
        if (layer) return layer->state().config();
    throw std::runtime_error("MTP draft layer needs a trunk with at least one full-attention layer");
}

SequenceStatus Qwen4ExpSession::sequence_status() const {
    return {epoch_, position_, valid_, last_hidden_valid_, logits_valid_};
}

SequenceCheckpoint Qwen4ExpSession::checkpoint() const {
    require(valid_, "cannot checkpoint an invalid session");
    SequenceCheckpoint state;
    state.tokens = committed_;
    state.epoch = epoch_;
    state.position = position_;
    state.last_window_tokens = last_window_tokens_;
    state.valid = valid_;
    state.last_hidden_valid = last_hidden_valid_;
    state.logits_valid = logits_valid_;
    if (last_hidden_valid_) state.residual = residual_;
    if (logits_valid_) state.logits = logits_;
    state.gdn.resize(layer_count_);
    state.qsa.resize(layer_count_);
    state.ple.resize(layer_count_);
    for (size_t layer = 0; layer < layer_count_; ++layer) {
        if (gdn_[layer]) state.gdn[layer] = gdn_[layer]->snapshot();
        if (qsa_[layer]) state.qsa[layer] = qsa_[layer]->snapshot();
        if (ple_[layer]) state.ple[layer] = ple_[layer]->snapshot();
    }
    return state;
}

SequenceWindow Qwen4ExpSession::window_checkpoint() const {
    require(valid_, "cannot checkpoint an invalid session");
    SequenceWindow state;
    state.position = position_;
    state.last_window_tokens = last_window_tokens_;
    state.valid = valid_;
    state.last_hidden_valid = last_hidden_valid_;
    state.logits_valid = logits_valid_;
    state.committed_size = committed_.size();
    if (last_hidden_valid_) state.residual = residual_;
    if (logits_valid_) state.logits = logits_;
    state.gdn.resize(layer_count_);
    state.qsa.resize(layer_count_);
    state.ple.resize(layer_count_);
    for (size_t layer = 0; layer < layer_count_; ++layer) {
        if (gdn_[layer]) state.gdn[layer] = gdn_[layer]->snapshot();
        if (qsa_[layer]) state.qsa[layer] = qsa_[layer]->window_state();
        if (ple_[layer]) state.ple[layer] = ple_[layer]->snapshot();
    }
    return state;
}

void Qwen4ExpSession::restore_window(const SequenceWindow& state) {
    require(state.valid, "cannot restore an invalid window");
    require(state.position <= context_ && state.committed_size <= committed_.size(),
            "window position is invalid");
    require(state.gdn.size() == layer_count_ && state.qsa.size() == layer_count_ &&
            state.ple.size() == layer_count_, "window layer count differs");
    if (state.last_hidden_valid) require(state.residual.size() == residual_.size(), "window residual differs");
    if (state.logits_valid) require(state.logits.size() == logits_.size(), "window logits differ");
    for (size_t layer = 0; layer < layer_count_; ++layer) {
        require(gdn_[layer] == nullptr || !state.gdn[layer].empty(), "window is missing a GDN layer");
        require(qsa_[layer] == nullptr || state.qsa[layer].raw_block.size() > 0, "window is missing a QSA layer");
        require(ple_[layer] == nullptr || !state.ple[layer].empty(), "window is missing a PLE layer");
    }
    try {
        for (size_t layer = 0; layer < layer_count_; ++layer) {
            if (gdn_[layer]) gdn_[layer]->restore(state.gdn[layer]);
            if (qsa_[layer]) qsa_[layer]->restore_window(state.qsa[layer]);
            if (ple_[layer]) ple_[layer]->restore(state.ple[layer]);
        }
        committed_.resize(state.committed_size);
        if (state.last_hidden_valid) residual_ = state.residual;
        if (state.logits_valid) logits_ = state.logits;
        position_ = state.position;
        last_window_tokens_ = state.last_window_tokens;
        last_hidden_valid_ = state.last_hidden_valid;
        logits_valid_ = state.logits_valid;
        valid_ = true;
    } catch (...) {
        valid_ = false;
        throw;
    }
}

void Qwen4ExpSession::restore(const SequenceCheckpoint& state) {
    require(state.valid, "cannot restore an invalid checkpoint");
    require(state.position <= context_, "checkpoint exceeds context");
    require(state.tokens.size() == state.position, "checkpoint token/position mismatch");
    require(state.gdn.size() == layer_count_ && state.qsa.size() == layer_count_ &&
            state.ple.size() == layer_count_, "checkpoint layer count differs");
    if (state.last_hidden_valid)
        require(state.residual.size() == residual_.size(), "checkpoint residual shape differs");
    if (state.logits_valid)
        require(state.logits.size() == logits_.size(), "checkpoint logits shape differs");
    for (size_t layer = 0; layer < layer_count_; ++layer) {
        require(gdn_[layer] == nullptr || !state.gdn[layer].empty(), "checkpoint is missing a GDN layer");
        require(qsa_[layer] == nullptr || !state.qsa[layer].empty(), "checkpoint is missing a QSA layer");
        require(ple_[layer] == nullptr || !state.ple[layer].empty(), "checkpoint is missing a PLE layer");
    }
    try {
        for (size_t layer = 0; layer < layer_count_; ++layer) {
            if (gdn_[layer]) gdn_[layer]->restore(state.gdn[layer]);
            if (qsa_[layer]) qsa_[layer]->restore(state.qsa[layer]);
            if (ple_[layer]) ple_[layer]->restore(state.ple[layer]);
        }
        if (state.last_hidden_valid) residual_ = state.residual;
        if (state.logits_valid) logits_ = state.logits;
        committed_ = state.tokens;
        epoch_ = state.epoch;
        position_ = state.position;
        last_window_tokens_ = state.last_window_tokens;
        last_hidden_valid_ = state.last_hidden_valid;
        logits_valid_ = state.logits_valid;
        valid_ = true;
    } catch (...) {
        // A partially restored sequence must not be used or checkpointed.
        valid_ = false;
        throw;
    }
}

} // namespace ps5_native
