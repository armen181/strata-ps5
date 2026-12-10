// SPDX-License-Identifier: MIT
#pragma once
#include <functional>

#include "ps5_native/task_pool.hpp"
#include "ps5_native/dense_compute.hpp"
#include "ps5_native/dense_inventory.hpp"
#include "ps5_native/expert_compute.hpp"
#include "ps5_native/gdn_layer_compute.hpp"
#include "ps5_native/hc_compute.hpp"
#include "ps5_native/memory_plan.hpp"
#include "ps5_native/moe_compute.hpp"
#include "ps5_native/profile.hpp"
#include "ps5_native/ple_layer_compute.hpp"
#include "ps5_native/qsa_layer_compute.hpp"

#include "strata/core/geometry.hpp"

#include <cstdint>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata { class GgufModel; }
namespace strata::core { struct ModelGeometry; }
namespace ps5_native {

// One token at a time through the real qwen4exp trunk:
//
//   token embedding
//   -> for each layer: [PLE on its layer] -> HC attention mix ->
//      GDN / QSA -> HC attention combine -> HC FFN mix -> MoE -> HC FFN combine
//   -> final HC mixer (the output norm) -> output head -> logits
//
// The sublayer executors are the existing GdnLayerCompute, QsaLayerCompute,
// HcCompute, MoeCompute and PleLayerCompute. This class only owns their order,
// the residual streams and the two large tables the sublayers do not cover
// (token_embd.weight and output.weight). It is synchronous, single sequence,
// and processes one token per call; state lives in the sublayers.
struct SequenceStatus {
    uint64_t epoch = 0;
    uint32_t position = 0;
    bool valid = false;
    bool last_hidden_valid = false;
    bool logits_valid = false;
};

// Coherent, non-replay sequence snapshot. Each layer blob is versioned and
// checked against the current geometry on restore. QSA snapshots are the
// largest (FP32 K/V for the configured context), so callers should budget for
// them before taking many checkpoints.
struct SequenceCheckpoint {
    std::vector<int32_t> tokens;
    uint64_t epoch = 0;
    uint32_t position = 0;
    uint32_t last_window_tokens = 0;
    bool valid = false;
    bool last_hidden_valid = false;
    bool logits_valid = false;
    std::vector<float> residual;
    std::vector<float> logits;
    std::vector<std::vector<uint8_t>> gdn;
    std::vector<std::vector<uint8_t>> qsa;
    std::vector<std::vector<uint8_t>> ple;
};

// Bounded undo for a speculative draft window. QSA uses its small window undo;
// GDN/PLE use their full per-layer snapshots (GDN state dominates).
struct SequenceWindow {
    uint32_t position = 0;
    uint32_t last_window_tokens = 0;
    bool valid = false;
    bool last_hidden_valid = false;
    bool logits_valid = false;
    size_t committed_size = 0;
    std::vector<float> residual;
    std::vector<float> logits;
    std::vector<QsaWindowState> qsa;
    std::vector<std::vector<uint8_t>> gdn;
    std::vector<std::vector<uint8_t>> ple;
};

class Qwen4ExpSession {
public:
    struct Config {
        uint32_t max_tokens = 1;
        // Sequence context in tokens. It governs the QSA state footprint, the
        // memory plan and the engine's admission check, so a caller that wants
        // more than 32K gets a plan and a state sized for it instead of a
        // silently truncated one.
        uint32_t context_tokens = 32768;
        size_t matrix_budget = 8U << 20;
        size_t head_budget = 256U << 20;
        size_t qsa_state_budget = 256U << 20;
        size_t ple_state_budget = 32U << 20;
        uint32_t expert_slots = 4;
        uint32_t expert_cache_slots = 0;
        // Persistent expert payload budget in bytes (R04). Zero keeps the
        // entry-count-only policy. A non-zero budget is enforced by the stream
        // in addition to the slot count, so a plan cannot retain more payload
        // than it admitted.
        size_t expert_cache_bytes = 0;
        // Partition the persistent expert cache per layer. Decode walks layers
        // in order, so one global LRU evicts early-layer experts before the
        // next token needs them again. Requires the cache to hold at least one
        // entry per layer; the session disables it otherwise. This is a
        // replacement policy only and does not change any numerical result.
        bool expert_cache_layer_partitioned = true;
        unsigned expert_workers = 2;
        // Expert reads one worker submits together (ExpertStreamConfig::batch_requests).
        size_t expert_batch_requests = 0;
        // Requested expert staging/cache tier in bytes (expert_staging_mib). With
        // the memory plan, the plan admits as much of it as fits; 0 keeps the
        // fixed 256 MiB / 128-slot tier.
        size_t expert_stage_request = 0;
        // Layer-major prefill (opt-in). A prompt chunk of up to this many tokens
        // runs layer by layer: every 32-token window of the chunk passes layer L
        // before any window enters layer L+1, so the expert cache serves the
        // chunk's later windows and an expert is read at most once per layer per
        // chunk. Each layer owns its state, so the windows see exactly the inputs
        // of the window-major order and the results are identical. 0 keeps the
        // window-major prefill. The chunk's residual rows are held on the CPU
        // (tokens * streams * hidden * 4 bytes; 42 MB at 1024).
        uint32_t prefill_layer_major_tokens = 0;
        // Evaluate the experts whose reads are complete in one GPU submission
        // (MoeCompute::set_group_experts). Bit-identical; off by default.
        bool expert_group = false;
        // Expert slots sized per layer payload (ExpertStreamConfig::proportional_classes).
        bool expert_slot_classes_proportional = false;
        // Decode prefetch of the next layer's likely experts (count; 0 off).
        // Turns expert_group on. Bit-identical.
        uint32_t expert_predict = 0;
        // Extra CPU threads for QSA attention heads (0 = serial). Bit-identical.
        unsigned cpu_workers = 0;
        // Memory-plan reserve in bytes (0 = the default 1.5 GiB).
        size_t memory_reserve = 0;
        // Expert pack path (expert_pack.hpp). When set, the session validates
        // the pack and builds it first if it is missing or stale, then reads
        // every expert as one slot image. Empty keeps the three role reads.
        std::string expert_pack;
        // "host:port" of a read broker serving a copy of the same pack from another
        // device. Needs expert_workers >= 2; falls back to the local pack on failure.
        std::string expert_pack_remote;
        // A second copy of the pack as a local file (another file or device):
        // worker 1 reads it, so two readers never share one file. Empty = none.
        std::string expert_pack2;
        // Build a missing/stale pack at startup (slow inside the title sandbox: off by default).
        bool expert_pack_build = false;
        // Progress/diagnostic lines (pack build); may be empty.
        std::function<void(const std::string&)> log;
        size_t expert_stage_budget = 64U << 20;
        // Opt-in GPU attention. The CPU QSA cache remains for now, so the plan
        // charges a second device KV copy.
        bool gpu_qsa_attention = false;
        bool gpu_qsa_scores = false;
        bool gpu_qsa_norm = false;
        bool gpu_qsa_pool = false;
        // Opt-in GPU block-selection ranker. It needs device block scores, so
        // it is used only together with gpu_qsa_scores; otherwise the CPU
        // selection stays in charge.
        bool gpu_qsa_select = false;
        // Opt-in GPU HC boundaries (RMS norm, stream combine, residual write)
        // on every hyper-connection mixer, including the final one. The CPU
        // boundaries stay the default and the numerical reference.
        bool gpu_hc = false;
        // Settle dense residency from the enumerated inventory instead of
        // letting each constructor take what it can. Opt-in: false keeps the
        // older constructor-order behaviour for differential tests.
        bool planned_dense_residency = false;
        // R14: the explicitly approximate route policy. Off by default; enabled
        // only when a caller names it, and published with the response.
        uint32_t route_tail_rank = 0;
        uint32_t route_entry_cap = 0;
        bool route_rank_fold = false;
    // Opt-in GPU PLE recurrence. The CPU PleState remains the default and
        // the numerical reference.
        bool gpu_ple = false;
        bool use_memory_plan = false;
        uint64_t planned_required_bytes = 0;
        // The real model matches kCompiledGeometry. Tests use a tiny fixture
        // with the same tensor names but smaller widths, so they turn this off.
        bool strict_geometry = true;
    };

    Qwen4ExpSession(VulkanCompute&, const std::string& any_shard);
    Qwen4ExpSession(VulkanCompute&, const std::string& any_shard, const Config&);
    ~Qwen4ExpSession();

    Qwen4ExpSession(const Qwen4ExpSession&) = delete;
    Qwen4ExpSession& operator=(const Qwen4ExpSession&) = delete;

    void reset();
    SequenceStatus sequence_status() const;
    SequenceCheckpoint checkpoint() const;
    void restore(const SequenceCheckpoint&);
    // Bounded undo taken immediately before a draft window. It does not copy
    // the QSA K/V cache; rollback only truncates cells.
    SequenceWindow window_checkpoint() const;
    void restore_window(const SequenceWindow&);
    // `tokens` is one or more token IDs. Every token advances the recurrent
    // state; the returned logits are for the last token and remain valid until
    // the next evaluate().
    // Advance the trunk for every token. No final HC/output head is run, so a
    // prefill of P tokens does one head evaluation instead of P.
    void evaluate_trunk(const int32_t* tokens, uint32_t count);
    // Apply the final HC mixer and output head to the last trunk position.
    const float* evaluate_last_logits();
    // Rows of the last trunk window: `last_window()` positions, each
    // [streams][hidden], token-major. The verifier uses them for its per-row
    // logits, and the MTP draft layer pairs each row with the token that
    // followed it. Valid after a successful evaluate_trunk/evaluate.
    uint32_t last_window() const { return last_window_tokens_; }
    const float* last_residuals() const;
    // Project the output head for one position in the last trunk window.
    // Used by the verifier; index must be below window().
    const float* evaluate_logits_at(uint32_t index);
    const float* evaluate(const int32_t* tokens, uint32_t count);
    const std::vector<int32_t>& committed_tokens() const { return committed_; }
    uint64_t head_evaluations() const { return head_evaluations_; }
    uint64_t planned_required_bytes() const { return planned_required_bytes_; }
    // The plan actually used for this session and the exact allocations that
    // were tracked against it. `cpu_reserved_bytes` is the persistent CPU-side
    // reservation; Vulkan buffers are reported by the executor.
    const MemoryPlan& memory_plan() const { return plan_; }
    uint64_t cpu_reserved_bytes() const { return cpu_reserved_bytes_; }
    VulkanMemoryStats gpu_memory_stats() const;
    ExpertCacheStats expert_cache_stats() const;
    // Number of persistent expert-cache entries this session configured. Zero
    // means every expert read is a demand miss.
    uint32_t expert_cache_slots() const { return expert_cache_slots_; }
    // Route capture, forwarded to the expert stream. The trace is the real
    // routing of this session, used by a retention study.
    void start_expert_trace(size_t max_entries) { if (experts_) experts_->stream().start_route_trace(max_entries); }
    void stop_expert_trace() { if (experts_) experts_->stream().stop_route_trace(); }
    std::vector<uint64_t> expert_route_trace() const {
        return experts_ ? experts_->stream().route_trace() : std::vector<uint64_t>{};
    }
    // Phase label for the logical routes this sequence records: 0 prefill,
    // 1 decode, 2 draft/verify. The engine sets it around each phase so a trace
    // started before prefill cannot label prompt traffic as decode.
    void set_route_phase(uint32_t phase);
    // Forward the engine's profile to the expert stream, so queueing/service
    // latency and the reader counters become profile series (R01).
    void attach_profile(Profile* profile);
    // The dense inventory and the placement it settled on. Both are built before
    // any DenseCompute here, so residency is chosen once for the whole model
    // rather than by constructor order (R03).
    const DenseInventory& dense_inventory() const { return dense_inventory_; }
    const DensePlacementLog& dense_placement() const { return dense_placement_; }
    // R14: the effective approximate-route policy and its counters.
    std::string route_policy_label() const;
    uint64_t route_approximate_dropped() const;
    uint64_t route_tail_skipped() const;
    // Bounded cache-event capture, independent of the route trace.
    void start_cache_event_trace(size_t max_entries = 0) {
        if (experts_) experts_->stream().start_cache_event_trace(max_entries);
    }
    void stop_cache_event_trace() { if (experts_) experts_->stream().stop_cache_event_trace(); }
    std::vector<uint64_t> expert_cache_event_trace() const {
        return experts_ ? experts_->stream().cache_event_trace() : std::vector<uint64_t>{};
    }
    uint64_t model_read_bytes() const;
    // Wall time spent inside ReadSource::read_exact for this session. Measured
    // at the reader boundary, so it is storage/transfer time rather than a GPU
    // counter, and it never double counts the fence wait.
    uint64_t model_read_nanos() const;

    // Stale-logit guard: only a successful projection of the current final
    // hidden position exposes logits.
    const float* logits() const {
        if (!logits_valid_) throw std::runtime_error("logits are stale or invalid");
        return logits_.data();
    }
    uint32_t vocabulary() const { return vocabulary_; }
    // Shared-table access for the MTP draft layer, which has no embedding or
    // output head of its own. `embed_token` writes `hidden()` floats (the raw
    // dequantized row, with no normalization). `project_head` runs only the
    // output head over one already-mixed [hidden] vector; the draft layer has
    // its own final hyper-connection mixer, so the trunk's is not applied.
    uint32_t hidden() const { return hidden_; }
    uint32_t streams() const { return streams_; }
    void embed_token(int32_t token, float* out);
    void project_head(const float* final_hidden, float* logits_out);
    // The trunk's QSA attention geometry (head counts, widths, pooling block,
    // top-k, RoPE base and scale, epsilon), taken from a loaded QSA layer so a
    // draft layer cannot disagree with the trunk about it.
    QsaConfig attention_config() const;
    uint32_t layers() const { return layer_count_; }
    uint32_t context() const { return context_; }
    uint32_t window() const { return max_tokens_; }
    // Tokens the engine should hand evaluate_trunk per prefill call: the
    // layer-major chunk when that mode is on, otherwise one window.
    const std::string& expert_pack() const { return expert_pack_; }
    uint32_t prefill_chunk() const { return layer_major_tokens_ ? layer_major_tokens_ : max_tokens_; }
    const std::string& model_path() const { return model_path_; }
    const strata::core::ModelGeometry& geometry() const { return geometry_; }
    // Bytes a full checkpoint of the current sequence will occupy. It is an
    // upper bound (the QSA term counts the whole state buffer, including scratch
    // the snapshot does not serialize), so a caller that caches a prefix with
    // this budget cannot under-reserve.
    uint64_t checkpoint_bytes() const;

private:
    // Declared first so it is destroyed after every layer that uses it.
    std::unique_ptr<TaskPool> cpu_pool_;
    void gather_embedding(int32_t token, float* out);

    std::string model_path_;
    VulkanCompute& gpu_;
    MemoryPlan plan_;
    uint64_t cpu_reserved_bytes_ = 0;
    uint64_t previous_gpu_limit_ = 0;
    uint64_t previous_dense_limit_ = 0;
    bool limit_set_ = false;
    bool dense_limit_set_ = false;
    std::unique_ptr<strata::GgufModel> model_;
    DenseInventory dense_inventory_;
    DensePlacementLog dense_placement_;
    std::vector<std::shared_ptr<ReadSource>> sources_;
    std::unique_ptr<ExpertCompute> experts_;

    std::vector<std::unique_ptr<HcCompute>> hc_attn_, hc_ffn_;
    std::vector<std::unique_ptr<GdnLayerCompute>> gdn_;
    std::vector<std::unique_ptr<QsaLayerCompute>> qsa_;
    std::vector<std::unique_ptr<MoeCompute>> moe_;
    std::vector<std::unique_ptr<PleLayerCompute>> ple_; // one non-null slot per PLE layer

    strata::core::ModelGeometry geometry_{};

    std::unique_ptr<HcCompute> hc_head_;
    std::vector<std::unique_ptr<DenseCompute>> heads_;

    ExpertSpan embedding_{};
    uint32_t hidden_ = 0, streams_ = 0, vocabulary_ = 0, max_tokens_ = 1, layer_count_ = 0, context_ = 32768;
    uint32_t expert_cache_slots_ = 0;
    uint64_t head_evaluations_ = 0;
    std::shared_ptr<std::atomic<uint64_t>> read_bytes_ = std::make_shared<std::atomic<uint64_t>>(0);
    std::shared_ptr<std::atomic<uint64_t>> read_nanos_ = std::make_shared<std::atomic<uint64_t>>(0);
    uint32_t last_window_tokens_ = 0;
    bool valid_ = true;
    uint64_t epoch_ = 0;
    uint32_t position_ = 0;
    bool last_hidden_valid_ = false;
    std::vector<int32_t> committed_;
    bool logits_valid_ = false;
    uint64_t planned_required_bytes_ = 0;
    std::vector<float> embedded_, residual_, mixed_, logits_;
    uint32_t layer_major_tokens_ = 0;
    std::string expert_pack_;
    Profile* profile_ = nullptr;
    // ple, hc, qsa, gdn, moe wall seconds for the current trunk call.
    double stage_s_[5] = {0, 0, 0, 0, 0};
    void run_window_layer(size_t layer, const int32_t* tokens, float* r, uint32_t nt);
    void emit_stage_profile();
    std::vector<float> major_residual_;
    void evaluate_layer_major(const int32_t* tokens, uint32_t count);
    std::vector<uint8_t> raw_row_;
    std::vector<uint32_t> ple_layers_;
};

} // namespace ps5_native
