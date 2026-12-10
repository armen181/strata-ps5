// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/task_pool.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ps5_native {
struct QsaConfig {
    uint32_t heads=24, kv_heads=2, dimension=256, index_heads=4, index_dimension=128;
    uint32_t rotated=64, block=4, top_k=2048, context=32768;
    float epsilon=1e-6f, attention_scale=0;
    double rope_base=1e7;
};
struct QsaNorms { std::vector<float> query, key, index_query, index_key; };

// Small undo record for a bounded draft window. K/V cells beyond `cells` are
// overwritten before they can be read again, and a block that becomes
// incomplete again is rescored from `spare`; only the incomplete raw block and
// the first-key placeholder must be copied.
struct QsaWindowState {
    uint32_t cells = 0, base = 0;
    bool valid = true;
    std::vector<float> raw_block, spare;
};

// Exact FP64/FP32 buffer footprint for one QSA state at the given geometry.
// The memory plan and the constructor use this one function so their numbers
// cannot drift apart.
size_t qsa_state_buffer_bytes(const QsaConfig&);

// Single contiguous, causal text sequence. CPU correctness path with FP32 KV
// and pooled-key storage; FP64 reductions. No FP16/INT8 cache quantization,
// images, YaRN, cache eviction, paging, or shared sequence state.
class QsaState {
public:
    QsaState(const QsaConfig&, const QsaNorms&, size_t buffer_budget=256U<<20);
    void reset(uint32_t position_base=0);
    void invalidate() noexcept { valid_=false; }
    // q_gate is [head][query D, gate D]. Other inputs are contiguous per head.
    // Returns [head][D] after attention and sigmoid gating, before output GEMV.
    const float* step(const float* q_gate,const float* key,const float* value,
                      const float* index_query,const float* raw_index_key);
    // Split pipeline for a GPU attention consumer. prepare() performs norm/RoPE,
    // cache append, pooling, scoring and selection; attention_cpu() or an
    // external GPU consumer then produces the gated output.
    void prepare(const float* q_gate,const float* key,const float* value,
                 const float* index_query,const float* raw_index_key);
    // Split prepare for a GPU scoring consumer: cache/pooling first, then
    // scores arrive from device and selection runs on CPU.
    // With defer_pooling the cache cell is appended but the pooled row is left
    // to the caller; the return value says whether one is due.
    bool prepare_cache(const float* q_gate,const float* key,const float* value,
                       const float* index_query,const float* raw_index_key,
                       bool defer_pooling=false);
    // Cache path for externally normalized query/key/index-query (GPU stage).
    bool prepare_cache_normed(const float* query,const float* key,const float* index_query,
                              const float* q_gate,const float* value,const float* raw_index_key,
                              bool defer_pooling=false);
    // Append one cache cell and its raw index-key row. Returns true when the
    // cell completed a block, so a pooled row is due and CPU pooling was
    // skipped. Inputs must already be normalized (see prepare_cache_normed).
    bool append_cache_cell(const float* value,const float* raw_index_key);
    // Install a pooled row computed outside QsaState (the optional GPU path)
    // for the block completed by the last append. Validates the row and updates
    // pooled_updated()/pooled_update_index() like CPU pooling does.
    void install_pooled_row(const float* row);
    // Raw rows of the incomplete/just-completed block, [block][index_dimension].
    const float* raw_block() const { require_result();return raw_block_.data(); }
    uint32_t position() const { return base_+cells_; }
    void select_cpu();
    void select_from_scores(const float* block_scores,uint32_t total_blocks);
    // Install block scores without selecting. Used by the optional GPU ranker,
    // which needs the scores for cell_scores() and the expansion step.
    void install_block_scores(const float* block_scores,uint32_t total_blocks);
    // Same block expansion and final cell sort as select_from_scores, but the
    // block order (score descending, block index ascending) arrives from
    // outside. `count` must cover the blocks needed for `width`; extra entries
    // are ignored. The installed block scores must match the current cache.
    void select_from_block_order(const uint32_t* order,uint32_t count);
    bool pooled_updated() const { return pooled_updated_; }
    uint32_t pooled_update_index() const { return pooled_update_index_; }
    const float* pooled_row(uint32_t index) const { return pooled_.data()+size_t(index)*config_.index_dimension; }
    const float* spare() const { return spare_.data(); }
    const float* index_query() const { return index_query_.data(); }
    uint32_t complete_blocks() const { return cells_/config_.block; }
    uint32_t total_blocks() const { return complete_blocks()+(cells_%config_.block!=0); }
    const float* attention_cpu();
    // Optional CPU workers for attention_cpu: heads run in parallel, each with
    // the same arithmetic in the same order, so the output is bit-identical.
    // The pool must outlive this state. nullptr runs the heads serially.
    void set_pool(TaskPool* pool) { pool_ = pool; }
    const float* query() const { return query_.data(); }
    const float* gate() const { return gate_.data(); }
    const float* last_key() const { return key_.data(); }
    const float* last_value() const { return current_value_.data(); }
    uint32_t last_cell() const { return cells_ ? cells_ - 1 : 0; }
    void set_attention_output(const float*);
    const float* output() const { return output_.data(); }
    uint32_t size() const { return cells_; }
    bool valid() const { return valid_; }
    size_t buffer_bytes() const { return buffer_bytes_; }
    const QsaConfig& config() const { return config_; }
    // Diagnostic views, valid after a successful step until reset/next step.
    const std::vector<uint32_t>& selected() const;
    const float* cell_scores() const;
    const float* keys() const;
    const float* values() const;
    const float* pooled_keys() const;
    // Drop cells at and above `cells`. The K/V of dropped cells is overwritten
    // before it can be read again, so a speculative chain costs no copy.
    void truncate(uint32_t cells);
    // Authoritative cache views for a GPU consumer that must repopulate device
    // state after a full checkpoint restore. Unlike the diagnostic accessors
    // above these are valid with zero cells and expose only persistent state
    // (never scratch or selection).
    const float* key_cache() const { return keys_.data(); }
    const float* value_cache() const { return values_.data(); }
    const float* pooled_cache() const { return pooled_.data(); }
    // Dense-attention path, used by the MTP draft layer whose attention is dense
    // over every cell it has seen (identical to the block selection below its
    // top_k window). It skips the indexer entirely: no index query, no pooling
    // and no block scores, so the caller supplies no index inputs. Selection is
    // every cell in index order, and cell_scores() is not meaningful afterwards.
    void append_dense(const float* key, const float* value);
    const float* step_dense(const float* q_gate, const float* key, const float* value);
    void select_all_cells();
    // Persistent sequence state only: KV cells, pooled index cells, incomplete
    // raw block and the first-key placeholder. Scratch/selection is recomputed.
    // The active prefix only: `cells` K/V rows, the pooled row of every complete
    // block, the incomplete raw block and its spare. A snapshot taken after a
    // short prompt is therefore small, instead of always carrying the whole
    // configured context. `buffer_bytes()` remains the allocation footprint.
    std::vector<uint8_t> snapshot() const;
    size_t snapshot_bytes() const;
    void restore(const std::vector<uint8_t>&);
    QsaWindowState window_state() const;
    void restore_window(const QsaWindowState&);
private:
    QsaConfig config_;
    QsaNorms norms_;
    uint32_t cells_=0, base_=0;
    uint32_t block_scores_total_=0;
    bool valid_=true;
    bool pooled_updated_=false;
    uint32_t pooled_update_index_=0;
    size_t buffer_bytes_=0;
    std::vector<float> keys_, values_, pooled_, raw_block_, spare_, query_, key_, index_query_, output_, gate_, current_value_, scores_, block_scores_;
    std::vector<double> pooled_mean_, attention_scores_;
    std::vector<uint32_t> selected_;
    TaskPool* pool_ = nullptr;
    // Per-worker attention scratch: scores over the selected cells and one
    // value accumulator per dimension.
    std::vector<std::vector<double>> worker_scores_, worker_values_;
    void require_result() const;
    void normalize(const float*,const std::vector<float>&,float*,uint32_t) const;
    void rotate(float*,uint32_t,uint32_t) const;
    void append_and_pool(const float* value,const float* raw_index_key);
    void pool_cpu();
};
} // namespace ps5_native
