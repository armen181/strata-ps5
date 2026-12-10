// SPDX-License-Identifier: MIT
#include "ps5_native/memory_plan.hpp"
#include "ps5_native/qsa_state.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>

#ifdef __PROSPERO__
extern "C" int64_t sceKernelGetDirectMemorySize(void);
extern "C" int sceKernelAvailableDirectMemorySize(int64_t start, int64_t end, size_t alignment,
                                                  int64_t *at, size_t *bytes);
#endif

namespace ps5_native {
namespace {
[[maybe_unused]] constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;
constexpr uint64_t kMiB = 1024ULL * 1024;

void discover(uint64_t& total, uint64_t& available, bool& synthetic) {
#ifdef __PROSPERO__
    synthetic = false;
    const int64_t size = sceKernelGetDirectMemorySize();
    if (size <= 0) throw std::runtime_error("native direct-memory total query failed");
    total = uint64_t(size);
    uint64_t free_total = 0;
    int64_t cursor = 0;
    bool first = true;
    for (int i = 0; i < 64 && cursor < int64_t(total); ++i) {
        int64_t at = 0;
        size_t bytes = 0;
        const int rc = sceKernelAvailableDirectMemorySize(cursor, int64_t(total), 0x10000, &at, &bytes);
        if (rc != 0) {
            if (first) throw std::runtime_error("native direct-memory availability query failed");
            break;
        }
        first = false;
        free_total += bytes;
        if (at + int64_t(bytes) <= cursor) break;
        cursor = at + int64_t(bytes);
    }
    if (first || free_total == 0)
        throw std::runtime_error("native direct-memory availability query returned no free range");
    available = free_total;
#else
    // Host-only synthetic capacity. Never used for native admission.
    synthetic = true;
    total = 16 * kGiB;
    available = 15 * kGiB;
#endif
}

uint64_t add(uint64_t a, uint64_t b) {
    if (a > UINT64_MAX - b) throw std::runtime_error("memory plan overflow");
    return a + b;
}

uint64_t mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::runtime_error("memory plan overflow");
    return a * b;
}

uint64_t qsa_layer_bytes(const MemoryPlanGeometry& geometry) {
    if (geometry.qsa_state_per_layer) return geometry.qsa_state_per_layer;
    QsaConfig config;
    config.context = geometry.context_tokens;
    config.heads = geometry.qsa_heads;
    config.kv_heads = geometry.qsa_kv_heads;
    config.dimension = geometry.qsa_head_dim;
    config.index_heads = geometry.qsa_index_heads;
    config.index_dimension = geometry.qsa_index_dim;
    config.block = geometry.qsa_block;
    return qsa_state_buffer_bytes(config);
}

uint64_t hc_boundary_bytes(const MemoryPlanGeometry& geometry) {
    // One HcGpu working set holds residual, normalized and output copies of the
    // [streams][hidden] residual, a [hidden] block row and a [hidden] mixed row,
    // plus the [streams*hidden] gamma. Trunk mixers use the prefill window; the
    // final mixer is a single token.
    const uint64_t stream_row = mul(mul(geometry.hidden, geometry.streams), geometry.prefill_window);
    const uint64_t trunk = add(add(mul(stream_row, 3), mul(mul(geometry.hidden, geometry.prefill_window), 2)),
                               mul(geometry.hidden, geometry.streams));
    const uint64_t head = add(add(mul(mul(geometry.hidden, geometry.streams), 3), mul(geometry.hidden, 2)),
                              mul(geometry.hidden, geometry.streams));
    return mul(add(mul(trunk, mul(2, geometry.layers)), head), 4);
}

uint64_t ple_gpu_layer_bytes(const MemoryPlanGeometry& geometry) {
    // PleStateGpu holds packed inputs (3*channels), packed constants
    // (3*channels + channels*kernel), the history ring and one output row.
    const uint64_t channels = mul(geometry.hidden, geometry.streams);
    const uint64_t kernel = geometry.ple_kernel ? geometry.ple_kernel : 1;
    const uint64_t history = mul(kernel - 1, geometry.ple_ngram);
    uint64_t floats = mul(channels, add(add(history, 7), kernel));
    if (!history) floats = add(floats, 1); // one host-mapped placeholder word
    return mul(floats, 4);
}

// Padded power-of-two block count for the GPU selection ranker, capped at its
// compiled capacity.
uint64_t rank_padded(uint64_t blocks) {
    uint64_t n = 1;
    while (n < blocks) n <<= 1;
    return std::min<uint64_t>(n, 16384);
}

uint64_t gdn_layer_bytes(const MemoryPlanGeometry& geometry) {
    // Convolution history plus the recurrent matrix, from the model geometry
    // rather than a hard-coded 128/48 pair. GdnCompute keeps `kernel - 1`
    // history rows of `(2*key_heads + value_heads) * state_size` channels, and
    // a [state_size][value_heads][state_size] FP32 recurrent matrix.
    const uint64_t key = geometry.gdn_state_size ? geometry.gdn_state_size : 128;
    const uint64_t channels = (2 * uint64_t(geometry.gdn_key_heads) + geometry.gdn_value_heads) * key;
    const uint64_t taps = uint64_t(geometry.gdn_conv_kernel ? geometry.gdn_conv_kernel - 1 : 3);
    const uint64_t history = mul(mul(channels, taps), 4);
    const uint64_t recurrent = mul(mul(key, key), mul(geometry.gdn_value_heads, 4));
    return add(history, recurrent);
}

uint64_t activation_bytes(const MemoryPlanGeometry& geometry) {
    // Fixed per-layer working set plus the token-major session arrays. This is
    // the term that must respond to the prefill window instead of being a
    // constant that ignores it.
    const uint64_t base = 128 * kMiB;
    const uint64_t residual = mul(mul(mul(geometry.hidden, geometry.streams + 2), geometry.prefill_window), 4);
    const uint64_t logits = mul(geometry.vocabulary, 4);
    return add(base, add(residual, logits));
}

MemoryPlan build(const MemoryPlanGeometry& g, uint64_t dense_resident, uint64_t staging, uint32_t slots) {
    if (!g.context_tokens || !g.prefill_window) throw std::runtime_error("memory plan needs a context and prefill window");
    if (!g.layers || !g.qsa_layers || !g.gdn_layers || g.qsa_layers + g.gdn_layers != g.layers)
        throw std::runtime_error("memory plan needs a complete QSA/GDN layer split");
    MemoryPlan p;
    p.context_tokens = g.context_tokens;
    p.prefill_window = g.prefill_window;
    p.qsa_layers = g.qsa_layers;
    p.gdn_layers = g.gdn_layers;
    discover(p.total_bytes, p.available_bytes, p.synthetic);
    p.reserve_bytes = g.reserve_bytes ? g.reserve_bytes : 1536 * kMiB;
    const uint64_t qsa_per_layer = qsa_layer_bytes(g);
    p.qsa_state_bytes = mul(qsa_per_layer, g.qsa_layers);
    p.gdn_state_bytes = mul(gdn_layer_bytes(g), g.gdn_layers);
    p.ple_state_bytes = 32 * kMiB;
    p.head_bytes = g.head_bytes;
    p.dense_resident_bytes = dense_resident;
    p.activation_bytes = activation_bytes(g);
    p.staging_bytes = staging;
    if (g.gpu_qsa_attention) {
        QsaConfig qsa;
        qsa.context = g.context_tokens;
        qsa.kv_heads = g.qsa_kv_heads;
        qsa.dimension = g.qsa_head_dim;
        // Device interleaved keys+values: context * 2 * kv_heads * dim * 4.
        p.qsa_gpu_bytes = mul(mul(mul(uint64_t(g.context_tokens), 2 * uint64_t(qsa.kv_heads)),
                                  uint64_t(qsa.dimension)), 4);
        p.qsa_gpu_bytes = mul(p.qsa_gpu_bytes, g.qsa_layers);
    }
    if (g.gpu_qsa_scores || g.gpu_qsa_norm || g.gpu_qsa_pool || g.gpu_qsa_select) {
        QsaConfig qsa;
        qsa.context = g.context_tokens;
        qsa.heads = g.qsa_heads;
        qsa.kv_heads = g.qsa_kv_heads;
        qsa.dimension = g.qsa_head_dim;
        qsa.index_heads = g.qsa_index_heads;
        qsa.index_dimension = g.qsa_index_dim;
        qsa.block = g.qsa_block;
        const uint64_t blocks = uint64_t(g.context_tokens) / qsa.block + 1;
        uint64_t per_layer = 0;
        if (g.gpu_qsa_scores)
            per_layer = add(per_layer, add(mul(blocks, qsa.index_dimension * 4), mul(blocks, 4)));
        if (g.gpu_qsa_norm)
            per_layer = add(per_layer, mul(add(add(mul(qsa.heads, qsa.dimension),
                        add(mul(qsa.kv_heads, qsa.dimension), mul(qsa.index_heads, qsa.index_dimension))),
                        add(std::max(qsa.dimension, qsa.index_dimension), 1)), 4));
        if (g.gpu_qsa_pool)
            per_layer = add(per_layer, mul(add(add(mul(qsa.block, qsa.index_dimension), qsa.index_dimension),
                        add(qsa.index_dimension, 1)), 4));
        if (g.gpu_qsa_select)
            // Score bits and block indices, 4 bytes each, plus two 4-byte
            // reserved buffers.
            per_layer = add(per_layer, add(mul(rank_padded(blocks), 8), 8));
        p.qsa_gpu_bytes = add(p.qsa_gpu_bytes, mul(per_layer, g.qsa_layers));
    }
    if (g.gpu_hc) p.hc_gpu_bytes = hc_boundary_bytes(g);
    if (g.gpu_ple) p.ple_gpu_bytes = mul(ple_gpu_layer_bytes(g), g.ple_layers);
    p.metadata_bytes = 64 * kMiB;
    // One full sequence checkpoint: QSA state, GDN recurrent state, PLE history
    // and the session arrays. It is reported, not added to required_bytes: a
    // request that never checkpoints does not pay it, and a caller that keeps a
    // cached prefix must reserve it separately.
    p.checkpoint_bytes = add(p.qsa_state_bytes, p.gdn_state_bytes);
    p.checkpoint_bytes = add(p.checkpoint_bytes, p.ple_state_bytes);
    p.checkpoint_bytes = add(p.checkpoint_bytes, p.activation_bytes);
    // Per-matrix bound. 64 MiB keeps the largest real projection (the BF16
    // PLE key, 52.4 MB) resident with a >= 1 GiB budget; at 16 MiB it was
    // re-read from storage on every trunk pass.
    p.dense_tile_bytes = dense_resident >= 1024 * kMiB ? 64 * kMiB : 8 * kMiB;
    p.head_budget = std::min<uint64_t>(256 * kMiB, std::max<uint64_t>(64 * kMiB, g.head_bytes / 2 + 4 * kMiB));
    p.qsa_state_budget = add(qsa_per_layer, 16 * kMiB);
    p.ple_state_budget = 32 * kMiB;
    p.expert_stage_budget = staging;
    p.expert_slots = slots;
    p.cpu_reserved_bytes = p.reserve_bytes;
    p.cpu_reserved_bytes = add(p.cpu_reserved_bytes, p.qsa_state_bytes);
    p.cpu_reserved_bytes = add(p.cpu_reserved_bytes, p.gdn_state_bytes);
    p.cpu_reserved_bytes = add(p.cpu_reserved_bytes, p.ple_state_bytes);
    p.cpu_reserved_bytes = add(p.cpu_reserved_bytes, p.activation_bytes);
    p.cpu_reserved_bytes = add(p.cpu_reserved_bytes, p.metadata_bytes);
    p.untracked_cpu_bytes = 256 * kMiB;
    p.cpu_reserved_bytes = add(p.cpu_reserved_bytes, p.untracked_cpu_bytes);
    p.required_bytes = add(p.cpu_reserved_bytes, p.head_bytes);
    p.required_bytes = add(p.required_bytes, p.dense_resident_bytes);
    p.required_bytes = add(p.required_bytes, p.staging_bytes);
    p.required_bytes = add(p.required_bytes, p.qsa_gpu_bytes);
    p.required_bytes = add(p.required_bytes, p.hc_gpu_bytes);
    p.required_bytes = add(p.required_bytes, p.ple_gpu_bytes);
    p.gpu_limit_bytes = p.available_bytes > p.cpu_reserved_bytes
                            ? p.available_bytes - p.cpu_reserved_bytes : 0;
    // What the trunk itself reserves on that GPU pool. `cpu_reserved_bytes` and
    // the untracked allowance are already subtracted from the limit, so they must
    // not be counted twice here.
    const uint64_t trunk_gpu = add(add(p.dense_resident_bytes, p.staging_bytes), p.head_bytes);
    const uint64_t trunk_stages = add(add(p.qsa_gpu_bytes, p.hc_gpu_bytes), p.ple_gpu_bytes);
    const uint64_t trunk_total = add(trunk_gpu, trunk_stages);
    p.gpu_unreserved_bytes = p.gpu_limit_bytes > trunk_total ? p.gpu_limit_bytes - trunk_total : 0;
    p.limiting = "direct memory pool";
    return p;
}

} // namespace

MemoryPlan make_memory_plan(const MemoryPlanGeometry& geometry) {
    // Start with an aggregate dense budget large enough for the real pack's
    // ~3.7 GiB of dense matrices, then reduce optional categories before
    // refusing admission. Head/state/QSA remain reserved.
    if (geometry.expert_stage_request && geometry.expert_slot_bytes) {
        // A requested expert tier: the largest staging, in 64 MiB steps down
        // from the request, whose total fits the pool and whose GPU categories
        // fit the GPU limit. The fixed tier below is the floor.
        const auto fits = [](const MemoryPlan& p) {
            const uint64_t gpu = add(add(add(p.dense_resident_bytes, p.staging_bytes), p.head_bytes),
                                     add(add(p.qsa_gpu_bytes, p.hc_gpu_bytes), p.ple_gpu_bytes));
            return p.required_bytes <= p.available_bytes && gpu <= p.gpu_limit_bytes;
        };
        const uint64_t step = 64 * kMiB;
        for (uint64_t staging = geometry.expert_stage_request; staging > 256 * kMiB;
             staging = staging > step ? staging - step : 0) {
            const uint64_t slots64 = staging / geometry.expert_slot_bytes;
            if (slots64 < 128) break;
            const uint32_t slots = uint32_t(std::min<uint64_t>(slots64, 8192));
            // The 4 GiB dense figure also covers each matrix's activation
            // buffers and the other per-layer GPU buffers (about 1 GB on the
            // real model: 4.45 GB of non-staging allocations against 3.41 GB of
            // dense weights), so it is not trimmed to the weight bytes.
            MemoryPlan plan = build(geometry, 4 * kGiB, uint64_t(slots) * geometry.expert_slot_bytes, slots);
            if (fits(plan)) {
                plan.limiting = staging == geometry.expert_stage_request
                    ? "requested expert tier admitted" : "expert tier reduced to fit the pool";
                return plan;
            }
        }
    }
    MemoryPlan plan = build(geometry, 4 * kGiB, 256 * kMiB, 128);
    if (plan.required_bytes <= plan.available_bytes) return plan;
    plan = build(geometry, 1536 * kMiB, 128 * kMiB, 64);
    if (plan.required_bytes <= plan.available_bytes) {
        plan.limiting = "aggregate dense budget and staging reduced";
        return plan;
    }
    plan = build(geometry, 512 * kMiB, 128 * kMiB, 64);
    if (plan.required_bytes <= plan.available_bytes) {
        plan.limiting = "dense residency and staging reduced";
        return plan;
    }
    char text[320];
    std::snprintf(text, sizeof(text),
                  "memory plan does not fit: required %llu MiB, available %llu MiB, "
                  "cpu-reserved %llu MiB, reserve %llu MiB",
                  static_cast<unsigned long long>(plan.required_bytes / kMiB),
                  static_cast<unsigned long long>(plan.available_bytes / kMiB),
                  static_cast<unsigned long long>(plan.cpu_reserved_bytes / kMiB),
                  static_cast<unsigned long long>(plan.reserve_bytes / kMiB));
    throw std::runtime_error(text);
}

MemoryPlan make_memory_plan(uint32_t context, uint32_t window, uint64_t head_bytes) {
    MemoryPlanGeometry geometry;
    geometry.context_tokens = context;
    geometry.prefill_window = window;
    geometry.head_bytes = head_bytes;
    return make_memory_plan(geometry);
}

std::string memory_plan_json(const MemoryPlan& p) {
    char text[1536];
    std::snprintf(text, sizeof(text),
                  "{\"synthetic\":%s,\"context_tokens\":%u,\"prefill_window\":%u,"
                  "\"qsa_layers\":%u,\"gdn_layers\":%u,"
                  "\"total_bytes\":%llu,\"available_bytes\":%llu,\"reserve_bytes\":%llu,"
                  "\"qsa_state_bytes\":%llu,\"gdn_state_bytes\":%llu,\"ple_state_bytes\":%llu,"
                  "\"head_bytes\":%llu,\"dense_resident_bytes\":%llu,\"activation_bytes\":%llu,"
                  "\"staging_bytes\":%llu,\"qsa_gpu_bytes\":%llu,\"hc_gpu_bytes\":%llu,\"ple_gpu_bytes\":%llu,\"metadata_bytes\":%llu,\"required_bytes\":%llu,"
                  "\"checkpoint_bytes\":%llu,"
                  "\"cpu_reserved_bytes\":%llu,\"untracked_cpu_bytes\":%llu,\"gpu_limit_bytes\":%llu,"
                  "\"gpu_unreserved_bytes\":%llu,"
                  "\"dense_tile_bytes\":%llu,\"expert_slots\":%u,\"limiting\":\"%s\"}",
                  p.synthetic ? "true" : "false", p.context_tokens, p.prefill_window,
                  p.qsa_layers, p.gdn_layers,
                  static_cast<unsigned long long>(p.total_bytes),
                  static_cast<unsigned long long>(p.available_bytes),
                  static_cast<unsigned long long>(p.reserve_bytes),
                  static_cast<unsigned long long>(p.qsa_state_bytes),
                  static_cast<unsigned long long>(p.gdn_state_bytes),
                  static_cast<unsigned long long>(p.ple_state_bytes),
                  static_cast<unsigned long long>(p.head_bytes),
                  static_cast<unsigned long long>(p.dense_resident_bytes),
                  static_cast<unsigned long long>(p.activation_bytes),
                  static_cast<unsigned long long>(p.staging_bytes),
                  static_cast<unsigned long long>(p.qsa_gpu_bytes),
                  static_cast<unsigned long long>(p.hc_gpu_bytes),
                  static_cast<unsigned long long>(p.ple_gpu_bytes),
                  static_cast<unsigned long long>(p.metadata_bytes),
                  static_cast<unsigned long long>(p.required_bytes),
                  static_cast<unsigned long long>(p.checkpoint_bytes),
                  static_cast<unsigned long long>(p.cpu_reserved_bytes),
                  static_cast<unsigned long long>(p.untracked_cpu_bytes),
                  static_cast<unsigned long long>(p.gpu_limit_bytes),
                  static_cast<unsigned long long>(p.gpu_unreserved_bytes),
                  static_cast<unsigned long long>(p.dense_tile_bytes),
                  p.expert_slots, p.limiting.c_str());
    return text;
}

} // namespace ps5_native
