// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/dense_compute.hpp"
#include "ps5_native/expert_compute.hpp"
#include "ps5_native/hc_compute.hpp"
#include "ps5_native/model_weights.hpp"
#include "ps5_native/moe_compute.hpp"
#include "ps5_native/qsa_state.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ps5_native {
class Qwen4ExpSession;
struct SuffixDraft;

// The model's multi-token-prediction block (`mtp.*`) as a draft source for the
// verifier, following the linux engine (src/core/mtp.cpp and tools/mtp_probe.py).
//
// Indexing, in absolute sequence positions. Cell p pairs the trunk's final
// multi-stream residual at position p with the token at p+1, at RoPE position p,
// and predicts the token at p+2:
//
//   e  = fc_embedding * rms(embed(token), pre_fc_norm_embedding)
//   h  = fc_hidden applied per stream to rms(R_p, pre_fc_norm_hidden)
//   R' = h + e, in every stream
//   -> attention hyper-connection -> QSA attention (own K/V) -> MLP
//      hyper-connection -> MoE (routed + shared) -> residual write
//   -> this layer's final hyper-connection mixer -> the trunk's output head
//
// A cell's own post-MoE residual feeds the next step of a chain, and its
// prediction is the next draft token. Everything here affects only which drafts
// are offered: the verifier decides every emitted token, so a wrong draft costs
// work and never changes output. The engine test asserts that greedy output is
// identical with and without this class.
//
// Attention is DENSE over every cell the layer has seen. That equals the model's
// own block selection below its indexer window, and above it only draft quality
// changes, so the indexer tensors are not read.
//
// Cells are formed from the trunk's own residuals (`sync`, and `commit` for the
// single-token decode path), never from a fabricated history: a cell's input is
// always a residual the trunk actually produced at that position.
class MtpDrafter {
public:
    struct Config {
        // Drafts offered per round (1 offers exactly one).
        uint32_t max_draft_tokens = 4;
        // Cells the draft layer keeps; one K/V cell per position. Drafting stops
        // with last_error() set at this length instead of reading a truncated
        // history. 4096 cells is ~16 MB at the model's two 256-wide K/V heads.
        uint32_t context_tokens = 4096;
        size_t matrix_budget = 8U << 20;
        size_t state_budget = 128U << 20;
        uint32_t expert_slots = 4;
        uint32_t expert_cache_slots = 0;
        unsigned expert_workers = 2;
        size_t expert_stage_budget = 64U << 20;
        bool expert_cache_layer_partitioned = false;
        // Keep a copy of the last cell's `fc_hidden` output for a numerical
        // test. Off by default: inference never reads it.
        bool keep_hidden_projection = false;
        // Upper bound on the drafter's resident working set: the dense tile
        // budgets, the expert stage pool and the QSA cell state. Zero disables
        // the check. Checked before the large allocations, so a drafter that
        // cannot fit the caller's remaining budget is refused with both numbers
        // instead of failing halfway through construction.
        uint64_t resident_budget = 0;
    };

    // `mtp_gguf` is the native draft-layer pack. The trunk embedding table and
    // output head are shared through the session, so they are not duplicated.
    MtpDrafter(VulkanCompute&, Qwen4ExpSession&, const std::string& mtp_gguf);
    MtpDrafter(VulkanCompute&, Qwen4ExpSession&, const std::string& mtp_gguf, const Config&);
    ~MtpDrafter();
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    // Absolute position of the first cell, and of the next cell to form.
    uint32_t origin() const { return origin_; }
    uint32_t next_cell() const { return origin_ == UINT32_MAX ? 0 : origin_ + cells_; }
    uint32_t cells() const { return cells_; }
    uint32_t context() const { return context_; }
    uint32_t max_draft_tokens() const { return max_draft_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    uint64_t state_bytes() const { return attention_ ? attention_->buffer_bytes() : 0; }
    ExpertCacheStats expert_cache_stats() const;
    // Bytes read from the draft pack since construction. The drafter's sources
    // are separate from the trunk's, so this is the only place MTP I/O appears.
    uint64_t read_bytes() const;
    // Size of the pack file on disk (all shards).
    uint64_t pack_bytes() const { return pack_bytes_; }
    // Upper bound on the resident working set this drafter was built with.
    uint64_t planned_resident_bytes() const { return planned_resident_; }
    // The checkpoint tensors behind the pack, from `strata.mtp.source_sha256`
    // written by tools/pack_mtp_native.py. Empty when the pack carries none.
    const std::string& source_sha256() const { return source_sha256_; }
    // A cell exists that predicts the token at `position`.
    bool ready(uint32_t position) const;
    const std::string& last_error() const { return last_error_; }
    // Diagnostic (Config::keep_hidden_projection): the last cell's fc_hidden
    // output, token-major [streams][hidden]. Empty unless that option is set.
    const std::vector<float>& last_hidden_projection() const { return hidden_projection_; }
    // A cell exists and was built from trunk data rather than a proposal.
    bool confirmed(uint32_t position) const {
        const uint32_t slot = position % kCellRing;
        return cell_tag_[slot] == position && cell_confirmed_[slot] != 0;
    }
    // The indexing rule, stated once for tests and callers.
    static bool predicts(uint32_t cell_position, uint32_t position) { return position == cell_position + 2; }
    void reset();

    // Brings the cell cache up to date with trunk data. `rows` holds `count`
    // token-major rows of [streams][hidden] for positions base .. base+count-1,
    // and `tokens[i]` is the token at base+i+1, or -1 when it is not known yet.
    // Cells are formed in order; the last row therefore usually stays unformed
    // until the next token is decided.
    //
    // Called with the prefill window at the start of a request and with the
    // window a verify step just evaluated. Drops every speculative cell at or
    // above `base` first, so the cells inside the window are rebuilt from the
    // trunk's residuals rather than from a speculative chain.
    void sync(uint32_t base, const float* rows, const int32_t* tokens, uint32_t count);

    // The trunk's final residual row for one evaluated position. Kept for the
    // newest positions only; `commit` reads the row of the position it forms.
    void observe(uint32_t position, const float* row);
    // The token at cell+1 is decided. A confirmed cell whose token already
    // equals `token` is a no-op; otherwise every cell at or above `cell` is
    // dropped — including a speculative cell this position may hold — and
    // `cell` is rebuilt from its observed trunk residual. Used by the
    // single-token decode path, where the row for `cell` is one position behind
    // the row the session still holds.
    bool commit(uint32_t cell, int32_t token);

    // R13: after a verify window is accepted the cell at `draft_base - 1` can
    // still be speculative (formed by a previous propose() from a chain
    // residual rather than from the trunk's). That cell is the bridge between
    // the confirmed prefix and the newly synced window: if it is never
    // confirmed, every later draft is chained from a residual the trunk did not
    // produce. `confirm_bridge` commits it from the retained trunk row at that
    // position and the token the trunk actually emitted there. It returns false
    // (with last_error) when that row or token is not available, and it never
    // fabricates a cell.
    bool confirm_bridge(uint32_t cell, int32_t token);
    // Number of cells currently held that were not built from trunk data. At the
    // end of a request this is at most the trailing chain of the last propose();
    // a larger number means the verify window's tail was never rebuilt.
    uint32_t unconfirmed_cells() const;
    // Cells below `position` that are still speculative. After a sync or a
    // commit every cell below the next window base must have been built from
    // trunk data, so this is the quantity the audit's bridge defect inflates:
    // 12 resyncs left 12 unconfirmed cells below the window. It must be zero.
    uint32_t unconfirmed_below(uint32_t position) const;

    // Up to `max_tokens` drafts for the token at `position`: the first is the
    // prediction of cell position-2, the rest chain through cells this call
    // forms. Those cells are speculative until the next sync or commit.
    std::vector<int32_t> propose(uint32_t position, uint32_t max_tokens);
    // Drop every cell at or above `position`.
    void rollback(uint32_t position);

private:
    struct Weights;
    // Dense matrices the drafter constructs: fc_embedding, fc_hidden, q/k/v/o,
    // the three hyper-connections (3 + 3 + 2) and the MoE's four. Each may hold
    // up to `matrix_budget` resident, so this bounds the dense resident set.
    static constexpr uint32_t kDenseMatrices = 18;
    static constexpr uint32_t kCellRing = 24;
    static constexpr uint32_t kObservedRing = 32;

    // `confirmed` marks a cell built from a trunk residual and a decided token.
    // Cells formed while proposing are speculative until a commit or sync
    // replaces them.
    void form(uint32_t position, const float* residual, int32_t token, bool confirmed);
    void rms(const float* x, const float* gamma, float* out, uint32_t n) const;
    // Drops cells whose position is >= `position`.
    void truncate(uint32_t position);
    const float* cell_residual(uint32_t position) const;
    int32_t cell_prediction(uint32_t position) const;
    void remember(uint32_t position, const float* row);

    std::unique_ptr<Weights> weights_;
    VulkanCompute& gpu_;
    Qwen4ExpSession& session_;
    uint32_t hidden_ = 0, streams_ = 0, heads_ = 0, kv_heads_ = 0, head_dim_ = 0;
    uint32_t context_ = 0, max_draft_ = 0, vocabulary_ = 0;
    float epsilon_ = 1e-6f;
    uint64_t weight_bytes_ = 0;
    uint64_t pack_bytes_ = 0;
    uint64_t planned_resident_ = 0;
    std::string source_sha256_;

    std::unique_ptr<QsaState> attention_;
    std::unique_ptr<HcCompute> hc_attn_, hc_ffn_, hc_final_;
    std::unique_ptr<DenseCompute> fc_embedding_, fc_hidden_;
    std::unique_ptr<DenseCompute> q_proj_, k_proj_, v_proj_, o_proj_;
    std::unique_ptr<ExpertCompute> experts_;
    std::unique_ptr<MoeCompute> moe_;

    bool keep_hidden_projection_ = false;
    std::vector<float> hidden_projection_;   // diagnostic: last fc_hidden output
    std::vector<float> gamma_embedding_, gamma_hidden_;
    std::vector<float> embedded_, embed_normed_, hidden_normed_;
    std::vector<float> h_branch_, q_gate_, k_row_, v_row_, logits_, chain_residual_;
    // Ring of formed cells: tag is the absolute position, UINT32_MAX when empty.
    std::vector<uint32_t> cell_tag_;
    std::vector<float> cell_rows_;      // [ring][streams][hidden]
    std::vector<int32_t> cell_prediction_;
    std::vector<int32_t> cell_token_;
    std::vector<uint8_t> cell_confirmed_;
    std::vector<float> observed_;
    std::vector<uint32_t> observed_tag_;

    uint32_t origin_ = UINT32_MAX;
    uint32_t cells_ = 0;
    bool valid_ = true;
    std::string last_error_;
};
} // namespace ps5_native
