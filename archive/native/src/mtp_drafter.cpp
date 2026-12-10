// SPDX-License-Identifier: MIT
#include "ps5_native/mtp_drafter.hpp"

#include "ps5_native/qwen4exp_session.hpp"
#include "ps5_native/replay.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

// Counts what the draft layer reads. The drafter has its own sources, so the
// trunk's read/cache counters do not describe its I/O; a receipt that compares
// MTP off/on needs the term.
class CountingSource final : public ReadSource {
public:
    CountingSource(std::unique_ptr<ReadSource> inner, std::shared_ptr<std::atomic<uint64_t>> bytes)
        : inner_(std::move(inner)), bytes_(std::move(bytes)) {}
    const SourceInfo& info() const override { return inner_->info(); }
    void read_exact(uint64_t offset, size_t size, void* buffer) override {
        inner_->read_exact(offset, size, buffer);
        bytes_->fetch_add(uint64_t(size), std::memory_order_relaxed);
    }
private:
    std::unique_ptr<ReadSource> inner_;
    std::shared_ptr<std::atomic<uint64_t>> bytes_;
};

int32_t argmax(const float* values, uint32_t count) {
    require(values && count, "missing draft logits");
    int32_t best = 0;
    float best_value = values[0];
    for (uint32_t i = 1; i < count; ++i) {
        require(std::isfinite(values[i]), "nonfinite draft logit");
        if (values[i] > best_value) { best_value = values[i]; best = int32_t(i); }
    }
    return best;
}
} // namespace

// The draft layer's own file and readers, behind a pointer so the header stays
// free of the GGUF reader.
struct MtpDrafter::Weights {
    std::unique_ptr<strata::GgufModel> model;
    std::vector<std::shared_ptr<ReadSource>> sources;
    std::shared_ptr<std::atomic<uint64_t>> read_bytes = std::make_shared<std::atomic<uint64_t>>(0);
    MtpLayerWeights w;
};

MtpDrafter::MtpDrafter(VulkanCompute& gpu, Qwen4ExpSession& session, const std::string& mtp_gguf)
    : MtpDrafter(gpu, session, mtp_gguf, Config{}) {}

MtpDrafter::MtpDrafter(VulkanCompute& gpu, Qwen4ExpSession& session, const std::string& mtp_gguf,
                       const Config& config)
    : weights_(std::make_unique<Weights>()), gpu_(gpu), session_(session),
      hidden_(session.hidden()), streams_(session.streams()), context_(config.context_tokens),
      max_draft_(config.max_draft_tokens), vocabulary_(session.vocabulary()) {
    require(context_ >= 16 && context_ <= 131072, "invalid MTP draft context");
    require(max_draft_ >= 1 && max_draft_ <= 8, "invalid MTP draft count");
    require(hidden_ && streams_ >= 2 && vocabulary_, "invalid trunk geometry for the draft layer");
    require(kCellRing > 2 * max_draft_ + 4, "the draft cell ring is too small for its chain");
    const auto& geometry = session_.geometry();
    head_dim_ = uint32_t(geometry.head_dim);
    epsilon_ = float(geometry.rms_eps);

    weights_->model = std::make_unique<strata::GgufModel>(strata::GgufModel::open(mtp_gguf));
    // Pack identity: the on-disk size of every shard, and the provenance hash the
    // packer writes over the fetched tensors. Both are published so a receipt can
    // name the pack without hashing hundreds of megabytes at startup.
    for (size_t i = 0; i < weights_->model->size(); ++i)
        pack_bytes_ += weights_->model->shard(i).file_size();
    if (const auto* source = weights_->model->meta().get("strata.mtp.source_sha256");
        source && source->type == strata::MetaType::STRING)
        source_sha256_ = source->s;
    // The pack is a standalone file with its own shards; the same bounded reader
    // the trunk uses opens them.
    for (size_t i = 0; i < weights_->model->size(); ++i)
        weights_->sources.push_back(std::make_shared<CountingSource>(
            open_read_only_file(weights_->model->shard(i).path()), weights_->read_bytes));
    weights_->w = load_mtp_weights(*weights_->model, geometry, /*norms_are_raw=*/true);
    const MtpLayerWeights& w = weights_->w;

    // The trunk's attention geometry, so the draft layer cannot disagree with
    // the verifier about heads, widths, RoPE or scale. Only the number of cells
    // is the draft layer's own.
    QsaConfig attention = session_.attention_config();
    attention.context = context_;
    // Admit the drafter before the large allocations. The figure is an upper
    // bound: each dense matrix may hold a tile of at most `matrix_budget`, the
    // expert stage pool is capped by its own budget, and the cell state is the
    // exact QsaState footprint. The trunk's plan reserved none of this.
    planned_resident_ = uint64_t(kDenseMatrices) * config.matrix_budget +
                        config.expert_stage_budget + qsa_state_buffer_bytes(attention);
    if (config.resident_budget && planned_resident_ > config.resident_budget)
        throw std::runtime_error(
            "MTP needs up to " + std::to_string(planned_resident_) +
            " resident bytes, above the " + std::to_string(config.resident_budget) +
            "-byte budget left by the trunk plan");
    heads_ = attention.heads;
    kv_heads_ = attention.kv_heads;
    QsaNorms norms;
    norms.query = w.q_norm;
    norms.key = w.k_norm;
    // Dense attention never scores blocks, but QsaState still owns index-shaped
    // buffers sized by its config, so both vectors must match those widths.
    norms.index_query.assign(attention.index_dimension, 1.0f);
    norms.index_key.assign(attention.index_dimension, 1.0f);
    attention_ = std::make_unique<QsaState>(attention, norms, config.state_budget);

    auto dense = [&](const ExpertSpan& span, uint32_t columns, uint32_t rows, uint32_t tokens) {
        require(span.columns == columns && span.rows == rows, "MTP dense shape mismatch");
        require(tokens >= 1 && tokens <= 32, "MTP dense token window out of range");
        return std::make_unique<DenseCompute>(gpu_, span, weights_->sources[span.shard],
                                             config.matrix_budget, tokens);
    };
    // The embedding branch is one row. The hidden branch is one row PER STREAM:
    // fc_hidden is applied to each stream's own normalized residual, so its
    // executor must hold `streams` rows or the streams after the first would be
    // read from padding.
    fc_embedding_ = dense(w.fc_embedding, hidden_, hidden_, 1);
    fc_hidden_ = dense(w.fc_hidden, hidden_, hidden_, streams_);
    q_proj_ = dense(w.q_proj, hidden_, 2 * heads_ * head_dim_, 1);
    k_proj_ = dense(w.k_proj, hidden_, kv_heads_ * head_dim_, 1);
    v_proj_ = dense(w.v_proj, hidden_, kv_heads_ * head_dim_, 1);
    o_proj_ = dense(w.o_proj, heads_ * head_dim_, hidden_, 1);

    ExpertStreamConfig expert_config;
    expert_config.slots = config.expert_slots;
    expert_config.cache_slots = config.expert_cache_slots;
    expert_config.workers = config.expert_workers;
    expert_config.max_stage_bytes = config.expert_stage_budget;
    expert_config.layer_partitioned = config.expert_cache_layer_partitioned &&
                                      config.expert_cache_slots >= 1;
    experts_ = std::make_unique<ExpertCompute>(gpu_, std::vector<ExpertLayer>{w.experts},
                                               weights_->sources, 1, expert_config);
    MoeWeights moe;
    moe.hidden = hidden_;
    moe.intermediate = w.intermediate;
    moe.experts = w.experts_count;
    moe.top_k = w.top_k;
    moe.router = w.router;
    moe.gate = w.shared_gate_proj;
    moe.up = w.shared_up_proj;
    moe.down = w.shared_down_proj;
    moe.shared_gate = w.shared_gate;
    moe_ = std::make_unique<MoeCompute>(gpu_, *experts_, 0, moe, weights_->sources,
                                        config.matrix_budget, 1);

    hc_attn_ = std::make_unique<HcCompute>(gpu_, w.attn_hc, weights_->sources, config.matrix_budget, 1, epsilon_);
    hc_ffn_ = std::make_unique<HcCompute>(gpu_, w.mlp_hc, weights_->sources, config.matrix_budget, 1, epsilon_);
    hc_final_ = std::make_unique<HcCompute>(gpu_, w.final_hc, weights_->sources, config.matrix_budget, 1, epsilon_);

    gamma_embedding_ = w.pre_norm_embedding;
    gamma_hidden_ = w.pre_norm_hidden;
    require(gamma_embedding_.size() == hidden_ &&
            gamma_hidden_.size() == size_t(hidden_) * streams_, "MTP norm shape mismatch");

    weight_bytes_ = uint64_t(w.fc_embedding.bytes + w.fc_hidden.bytes + w.q_proj.bytes + w.k_proj.bytes +
                             w.v_proj.bytes + w.o_proj.bytes + w.router.bytes + w.shared_gate_proj.bytes +
                             w.shared_up_proj.bytes + w.shared_down_proj.bytes);
    for (const auto& role : w.experts.roles) weight_bytes_ += uint64_t(role.expert_stride()) * w.experts_count;

    const size_t stream_row = size_t(hidden_) * streams_;
    embedded_.resize(hidden_);
    embed_normed_.resize(hidden_);
    hidden_normed_.resize(stream_row);
    h_branch_.resize(stream_row);
    keep_hidden_projection_ = config.keep_hidden_projection;
    if (keep_hidden_projection_) hidden_projection_.assign(stream_row, 0.0f);
    q_gate_.resize(size_t(2) * heads_ * head_dim_);
    k_row_.resize(size_t(kv_heads_) * head_dim_);
    v_row_.resize(size_t(kv_heads_) * head_dim_);
    logits_.resize(vocabulary_);
    chain_residual_.resize(stream_row);
    cell_tag_.assign(kCellRing, UINT32_MAX);
    cell_rows_.assign(stream_row * kCellRing, 0.0f);
    cell_prediction_.assign(kCellRing, 0);
    cell_token_.assign(kCellRing, -1);
    cell_confirmed_.assign(kCellRing, 0);
    observed_.assign(stream_row * kObservedRing, 0.0f);
    observed_tag_.assign(kObservedRing, UINT32_MAX);
}

MtpDrafter::~MtpDrafter() = default;

void MtpDrafter::reset() {
    origin_ = UINT32_MAX;
    cells_ = 0;
    std::fill(cell_tag_.begin(), cell_tag_.end(), UINT32_MAX);
    std::fill(cell_confirmed_.begin(), cell_confirmed_.end(), 0);
    std::fill(cell_token_.begin(), cell_token_.end(), -1);
    std::fill(observed_tag_.begin(), observed_tag_.end(), UINT32_MAX);
    attention_->reset(0);
    last_error_.clear();
    valid_ = true;
}

ExpertCacheStats MtpDrafter::expert_cache_stats() const {
    return experts_ ? experts_->stream().cache_stats() : ExpertCacheStats{};
}

uint64_t MtpDrafter::read_bytes() const {
    return weights_ && weights_->read_bytes ? weights_->read_bytes->load(std::memory_order_relaxed) : 0;
}

void MtpDrafter::rms(const float* x, const float* gamma, float* out, uint32_t n) const {
    double square = 0;
    for (uint32_t d = 0; d < n; ++d) square += double(x[d]) * x[d];
    const float scale = float(1.0 / std::sqrt(square / n + epsilon_));
    for (uint32_t d = 0; d < n; ++d) out[d] = x[d] * scale * gamma[d];
}

void MtpDrafter::remember(uint32_t position, const float* row) {
    // Only the newest rows are kept; a chain never reads an old one, and a
    // whole-context buffer would be tens of megabytes for no benefit.
    const size_t stream_row = size_t(hidden_) * streams_;
    const size_t slot = position % kObservedRing;
    std::memcpy(observed_.data() + stream_row * slot, row, stream_row * 4);
    observed_tag_[slot] = position;
}

void MtpDrafter::observe(uint32_t position, const float* row) {
    require(row, "missing residual row");
    remember(position, row);
}

const float* MtpDrafter::cell_residual(uint32_t position) const {
    const uint32_t slot = position % kCellRing;
    return cell_tag_[slot] == position ? cell_rows_.data() + size_t(hidden_) * streams_ * slot : nullptr;
}

int32_t MtpDrafter::cell_prediction(uint32_t position) const {
    const uint32_t slot = position % kCellRing;
    return cell_tag_[slot] == position ? cell_prediction_[slot] : -1;
}

void MtpDrafter::truncate(uint32_t position) {
    if (origin_ == UINT32_MAX) return;
    const uint32_t keep = position <= origin_ ? 0 : std::min(position - origin_, cells_);
    if (keep >= cells_) return;
    attention_->truncate(keep);
    for (uint32_t i = keep; i < cells_; ++i) {
        const uint32_t slot = (origin_ + i) % kCellRing;
        cell_tag_[slot] = UINT32_MAX;
        cell_confirmed_[slot] = 0;
        cell_token_[slot] = -1;
    }
    cells_ = keep;
}

void MtpDrafter::rollback(uint32_t position) { truncate(position); }

bool MtpDrafter::ready(uint32_t position) const {
    return position >= 2 && cell_residual(position - 2) != nullptr;
}

void MtpDrafter::sync(uint32_t base, const float* rows, const int32_t* tokens, uint32_t count) {
    require(rows && tokens && count, "invalid MTP sync window");
    const size_t stream_row = size_t(hidden_) * streams_;
    if (origin_ == UINT32_MAX || base < origin_) {
        // A new request, or one that starts earlier: rebuild from this window.
        attention_->reset(base);
        std::fill(cell_tag_.begin(), cell_tag_.end(), UINT32_MAX);
        std::fill(cell_confirmed_.begin(), cell_confirmed_.end(), 0);
        std::fill(cell_token_.begin(), cell_token_.end(), -1);
        origin_ = base;
        cells_ = 0;
    }
    // Anything at or above the window was formed speculatively from the chain.
    truncate(base);
    try {
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t position = base + i;
            if (tokens[i] < 0) break;
            if (position < origin_ + cells_) continue;      // already confirmed
            if (position != origin_ + cells_) break;        // a gap: order is lost
            if (position - origin_ + 1 >= context_) break;
            form(position, rows + size_t(i) * stream_row, tokens[i], /*confirmed=*/true);
        }
    } catch (const std::exception& error) {
        valid_ = false;
        last_error_ = error.what();
        return;
    }
    // The rows just used stay readable for the next single-token commit, which
    // forms the cell that this window could not (its next token was unknown).
    const uint32_t keep = std::min(count, kObservedRing);
    for (uint32_t i = 0; i < keep; ++i)
        remember(base + count - keep + i, rows + size_t(count - keep + i) * stream_row);
    last_error_.clear();
}

uint32_t MtpDrafter::unconfirmed_cells() const {
    if (origin_ == UINT32_MAX) return 0;
    uint32_t count = 0;
    for (uint32_t i = 0; i < cells_; ++i) {
        const uint32_t position = origin_ + i;
        const uint32_t slot = position % kCellRing;
        if (cell_tag_[slot] != position) continue;
        if (!cell_confirmed_[slot]) ++count;
    }
    return count;
}

uint32_t MtpDrafter::unconfirmed_below(uint32_t position) const {
    if (origin_ == UINT32_MAX) return 0;
    uint32_t count = 0;
    for (uint32_t i = 0; i < cells_; ++i) {
        const uint32_t cell = origin_ + i;
        if (cell >= position) break;
        const uint32_t slot = cell % kCellRing;
        if (cell_tag_[slot] == cell && !cell_confirmed_[slot]) ++count;
    }
    return count;
}

bool MtpDrafter::confirm_bridge(uint32_t cell, int32_t token) {
    if (origin_ == UINT32_MAX) {
        last_error_ = "the draft layer was never synced for this request";
        return false;
    }
    if (token < 0) {
        last_error_ = "no target token is available for the draft bridge";
        return false;
    }
    // Already a confirmed cell with exactly this token: nothing to do.
    {
        const uint32_t slot = cell % kCellRing;
        if (cell_tag_[slot] == cell && cell_confirmed_[slot] && cell_token_[slot] == token) {
            last_error_.clear();
            return true;
        }
    }
    // The bridge must sit immediately before the window that was just synced.
    // Committing a position the trunk has not evaluated would invent history.
    if (cell < origin_ || cell > origin_ + cells_) {
        last_error_ = "the draft bridge is outside the retained cell window";
        return false;
    }
    // A cell this position is only legitimate when its trunk residual is still
    // retained; commit() performs that check and refuses otherwise.
    return commit(cell, token);
}

bool MtpDrafter::commit(uint32_t cell, int32_t token) {
    if (origin_ == UINT32_MAX) {
        last_error_ = "the draft layer was never synced for this request";
        return false;
    }
    if (cell < origin_) {
        last_error_ = "the draft layer no longer holds that position";
        return false;
    }
    {
        // A confirmed cell built from trunk data is already correct. A
        // *speculative* cell at this position — formed by propose() — is not:
        // it pairs a chain residual with a proposed token, so the corrected
        // token must replace it and invalidate its dependent tail.
        const uint32_t slot = cell % kCellRing;
        if (cell_tag_[slot] == cell && cell_confirmed_[slot] && cell_token_[slot] == token) {
            last_error_.clear();
            return true;
        }
    }
    const size_t stream_row = size_t(hidden_) * streams_;
    const size_t slot = cell % kObservedRing;
    if (observed_tag_[slot] != cell) {
        last_error_ = "no trunk residual for draft cell " + std::to_string(cell);
        return false;
    }
    // Replace whatever the previous round speculated at this position and above.
    truncate(cell);
    if (cell - origin_ + 1 >= context_) {
        last_error_ = "the draft layer reached its cell limit";
        return false;
    }
    if (cell != origin_ + cells_) {
        last_error_ = "the draft layer lost the cell order";
        return false;
    }
    try {
        form(cell, observed_.data() + stream_row * slot, token, /*confirmed=*/true);
        last_error_.clear();
        return true;
    } catch (const std::exception& error) {
        valid_ = false;
        last_error_ = error.what();
        return false;
    }
}

std::vector<int32_t> MtpDrafter::propose(uint32_t position, uint32_t max_tokens) {
    std::vector<int32_t> drafts;
    if (!max_tokens || !max_draft_ || position < 2) return drafts;
    if (origin_ == UINT32_MAX) {
        last_error_ = "the draft layer was never synced for this request";
        return drafts;
    }
    const float* residual = cell_residual(position - 2);
    if (!residual) {
        last_error_ = "no draft cell predicts position " + std::to_string(position);
        return drafts;
    }
    const uint32_t restore = cells_;
    try {
        drafts.push_back(cell_prediction(position - 2));
        std::memcpy(chain_residual_.data(), residual, chain_residual_.size() * 4);
        const uint32_t limit = std::min(max_tokens, max_draft_);
        uint32_t cell = position - 1;
        while (drafts.size() < limit) {
            if (cell - origin_ + 1 >= context_) break;
            // Cells must be formed in order; a gap means the previous round's
            // speculation was dropped, so stop rather than mis-index the cache.
            if (cell != origin_ + cells_) break;
            form(cell, chain_residual_.data(), drafts.back(), /*confirmed=*/false);
            drafts.push_back(cell_prediction(cell));
            std::memcpy(chain_residual_.data(), cell_residual(cell), chain_residual_.size() * 4);
            ++cell;
        }
        last_error_.clear();
        return drafts;
    } catch (const std::exception& error) {
        // A failed chain must not leave half-formed cells behind.
        truncate(origin_ + restore);
        last_error_ = error.what();
        return {};
    }
}

void MtpDrafter::form(uint32_t position, const float* residual, int32_t token, bool confirmed) {
    require(origin_ != UINT32_MAX, "draft layer is not synced");
    require(position == origin_ + cells_, "draft cells must be formed in order");
    require(position - origin_ < context_, "draft layer context exhausted");
    require(residual && token >= 0, "draft cell input is missing");
    // ---- the two input branches
    session_.embed_token(token, embedded_.data());
    rms(embedded_.data(), gamma_embedding_.data(), embed_normed_.data(), hidden_);
    const float* e = fc_embedding_->evaluate(embed_normed_.data(), 1);
    // pre_fc_norm_hidden is [streams][hidden] and normalizes each stream on its
    // own, as the linux engine's --mtp-hnorm stream does.
    for (uint32_t s = 0; s < streams_; ++s) {
        const float* in = residual + size_t(s) * hidden_;
        float* normalized = hidden_normed_.data() + size_t(s) * hidden_;
        rms(in, gamma_hidden_.data() + size_t(s) * hidden_, normalized, hidden_);
    }
    // One row per stream, not one row: each stream has its own normalized
    // residual in `hidden_normed_`, and fc_hidden is applied to each of them.
    const float* h = fc_hidden_->evaluate(hidden_normed_.data(), streams_);
    if (keep_hidden_projection_)
        std::memcpy(hidden_projection_.data(), h, hidden_projection_.size() * 4);
    // R' = h + e: the same embedding branch added to every stream.
    for (uint32_t s = 0; s < streams_; ++s) {
        float* out = h_branch_.data() + size_t(s) * hidden_;
        const float* hrow = h + size_t(s) * hidden_;
        for (uint32_t d = 0; d < hidden_; ++d) out[d] = hrow[d] + e[d];
    }
    // ---- attention hyper-connection, then dense attention on the layer's cache
    const float* attention_input = hc_attn_->read(h_branch_.data(), 1);
    const float* k = k_proj_->evaluate(attention_input, 1);
    const float* v = v_proj_->evaluate(attention_input, 1);
    std::memcpy(k_row_.data(), k, k_row_.size() * 4);
    std::memcpy(v_row_.data(), v, v_row_.size() * 4);
    const float* q_gate = q_proj_->evaluate(attention_input, 1);
    std::memcpy(q_gate_.data(), q_gate, q_gate_.size() * 4);
    const float* gated = attention_->step_dense(q_gate_.data(), k_row_.data(), v_row_.data());
    const float* attention_out = o_proj_->evaluate(gated, 1);
    hc_attn_->write(h_branch_.data(), attention_out, h_branch_.data(), 1);
    // ---- the MLP hyper-connection and the MoE
    const float* ffn_input = hc_ffn_->read(h_branch_.data(), 1);
    const float* ffn = moe_->evaluate(ffn_input, 1);
    hc_ffn_->write(h_branch_.data(), ffn, h_branch_.data(), 1);
    // ---- this layer's final mixer, then the trunk's output head
    const float* final_hidden = hc_final_->read(h_branch_.data(), 1);
    session_.project_head(final_hidden, logits_.data());
    const uint32_t slot = position % kCellRing;
    cell_tag_[slot] = position;
    std::memcpy(cell_rows_.data() + size_t(hidden_) * streams_ * slot, h_branch_.data(),
                h_branch_.size() * 4);
    cell_token_[slot] = token;
    cell_confirmed_[slot] = confirmed;
    cell_prediction_[slot] = argmax(logits_.data(), vocabulary_);
    ++cells_;
}
} // namespace ps5_native
