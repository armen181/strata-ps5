// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <string>

namespace ps5_native {

// The geometry the plan is derived from. Session code fills this from the real
// model rather than relying on the old 12/36 hard-coded layer split.
struct MemoryPlanGeometry {
    uint32_t context_tokens = 32768;
    uint32_t prefill_window = 32;
    uint32_t layers = 48;        // total trunk layers
    uint32_t qsa_layers = 12;    // layers with full attention
    uint32_t gdn_layers = 36;    // recurrent layers
    uint32_t hidden = 10240;
    uint32_t streams = 4;
    uint32_t vocabulary = 248320;
    uint64_t head_bytes = 337715200ULL;
    // GDN geometry, so the recurrent state estimate follows the model instead
    // of a hard-coded 128/48 pair. Defaults are the compiled geometry.
    uint32_t gdn_key_heads = 16;
    uint32_t gdn_value_heads = 48;
    uint32_t gdn_state_size = 128;
    uint32_t gdn_conv_kernel = 4;
    // QSA geometry, so the KV estimate follows the model too.
    uint32_t qsa_heads = 24;
    uint32_t qsa_kv_heads = 2;
    uint32_t qsa_head_dim = 256;
    uint32_t qsa_index_heads = 4;
    uint32_t qsa_index_dim = 128;
    uint32_t qsa_block = 4;
    // Exact per-layer QSA state footprint. Zero means "default QSA geometry at
    // context_tokens"; the session supplies the value from the loaded config.
    uint64_t qsa_state_per_layer = 0;
    // Requested expert staging tier (expert_staging_mib) and the bytes one
    // staging slot needs (the largest expert payload). With both set, the plan
    // grants the largest staging up to the request that still fits the pool and
    // the GPU limit, at one slot per `expert_slot_bytes`. Zero keeps the fixed
    // 256 MiB / 128-slot tier.
    uint64_t expert_stage_request = 0;
    uint64_t expert_slot_bytes = 0;
    // Headroom kept free for the UI, RADV and allocations the plan does not
    // track. Zero keeps the default 1.5 GiB. The console measured 1.69-1.85 GB
    // of the pool still free after load and a request with the default, so a
    // smaller reserve can go to the expert tier (memory_reserve_mib).
    uint64_t reserve_bytes = 0;
    // Opt-in GPU attention duplicates the QSA KV cache on device.
    bool gpu_qsa_attention = false;
    bool gpu_qsa_scores = false;
    bool gpu_qsa_norm = false;
    bool gpu_qsa_pool = false;
    // Opt-in GPU block-selection ranker. It sorts device block scores in
    // 2*N*4 bytes of key buffers plus a small scratch reservation per layer,
    // where N is the padded block count (at most 16384).
    bool gpu_qsa_select = false;
    // Opt-in GPU hyper-connection boundaries add small device working buffers
    // to every HC mixer (two per layer plus the final one).
    bool gpu_hc = false;
    // Opt-in GPU PLE recurrence adds one per-PLE-layer device state/constant
    // set. `ple_kernel`/`ple_ngram` should match the model metadata.
    bool gpu_ple = false;
    uint32_t ple_layers = 0;
    uint32_t ple_kernel = 4;
    uint32_t ple_ngram = 3;
};

// One budget for one physical direct-memory pool. The PS5's CPU-visible mapped
// buffers are not a second VRAM bank; every category below is admitted from
// the same pool. This is an admission plan plus an enforced upper bound on
// tracked allocations, not a claim of measured high-water.
struct MemoryPlan {
    bool synthetic = false;
    uint32_t context_tokens = 0;
    uint32_t prefill_window = 0;
    uint32_t qsa_layers = 0;
    uint32_t gdn_layers = 0;
    uint64_t total_bytes = 0;
    uint64_t available_bytes = 0;
    uint64_t reserve_bytes = 0;          // UI, RADV/runtime, fragmentation
    uint64_t qsa_state_bytes = 0;        // FP32 K/V for the configured context
    uint64_t gdn_state_bytes = 0;
    uint64_t ple_state_bytes = 0;
    uint64_t head_bytes = 0;             // immutable output head reservation
    uint64_t dense_resident_bytes = 0;   // expected resident dense budget
    uint64_t activation_bytes = 0;
    uint64_t staging_bytes = 0;          // expert I/O staging
    uint64_t qsa_gpu_bytes = 0;          // optional GPU attention KV duplicate
    uint64_t hc_gpu_bytes = 0;           // optional GPU HC boundary working set
    uint64_t ple_gpu_bytes = 0;          // optional GPU PLE recurrence state
    uint64_t metadata_bytes = 0;
    uint64_t required_bytes = 0;
    // One full sequence checkpoint. It is a CPU-side cost, not a GPU category,
    // and a caller that keeps a cached prefix must reserve it. Reported
    // separately so planned bytes, live GPU bytes, CPU state and a checkpoint
    // are never added up as if they were one quantity.
    uint64_t checkpoint_bytes = 0;
    // Categories that are not Vulkan buffers. Subtracting these from the free
    // pool gives the hard limit handed to VulkanCompute.
    uint64_t cpu_reserved_bytes = 0;
    // Conservative allowance for small per-layer CPU vectors that are not
    // individually instrumented yet (HC/MoE/PLE working buffers, allocator
    // rounding). It is subtracted from the GPU limit, never reported as used.
    uint64_t untracked_cpu_bytes = 0;
    uint64_t gpu_limit_bytes = 0;
    // The GPU pool left after the trunk's own admission: the GPU limit minus the
    // categories the trunk reserves on it (resident dense, staging, head and the
    // opt-in GPU stages). An optional component such as the MTP drafter must fit
    // inside this figure; nothing else guarantees it was reserved.
    uint64_t gpu_unreserved_bytes = 0;
    uint64_t dense_tile_bytes = 0;       // per-matrix streaming budget
    uint64_t head_budget = 0;            // per head segment
    uint64_t qsa_state_budget = 0;       // per QSA layer
    uint64_t ple_state_budget = 0;       // per PLE layer
    uint64_t expert_stage_budget = 0;
    uint32_t expert_slots = 0;
    std::string limiting;
};

MemoryPlan make_memory_plan(const MemoryPlanGeometry&);
MemoryPlan make_memory_plan(uint32_t context_tokens, uint32_t prefill_window,
                            uint64_t head_bytes = 337715200ULL);
std::string memory_plan_json(const MemoryPlan&);

} // namespace ps5_native
