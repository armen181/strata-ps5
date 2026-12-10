// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/dense_compute.hpp"
#include "ps5_native/vulkan_compute.hpp"
#include "ps5_native/expert_compute.hpp"
#include "ps5_native/model_weights.hpp"
#include <functional>
#include <string>

namespace ps5_native {
struct ExpertRoute { uint32_t expert=0; float weight=0; };
// Full softmax, stable top-k by probability (ties by index), then selected-sum
// normalization with the qwen4exp 2^-14 clamp. Rejects nonfinite logits.
std::vector<ExpertRoute> route_experts(const float* logits,uint32_t experts,uint32_t top_k);

// R14: the explicitly approximate route policy from the saved Linux fast preset.
// It is OFF by default and must be named in every receipt; it is not part of
// full-route parity and its quality label is `approximate`.
//
// The archived kernel (results/.../ecap-rank-build/q38-iq3s-tune5-ecap-rank.hip)
// and the tail-skip patch (results/.../tail-build/expert_source.cpp) define three
// separate rules. They are ported one by one because substituting one for
// another changes the output:
//
//   * entry cap  - keep the first K entries (anchor top-K) of each token, then
//                  the `cap - K` highest-weight later entries. Every other entry
//                  is *redirected*: its expert ID becomes a kept expert's ID (so
//                  a later reduction sums an extra copy of that expert with
//                  weight zero) and its weight becomes 0. It is not simply
//                  zeroed in place.
//   * rank fold  - the redirect target is chosen as `(fold + attempt) % count`
//                  with `attempt` bounded by the kept count, taking the first
//                  candidate whose carried rank (the minimum rank of that kept
//                  ID in the window) is <= the dropped entry's rank. Without the
//                  fold the target is `fold % count`.
//   * tail skip  - an expert that EVERY row of the window routes only at
//                  rank >= R, and that is not cache resident, is not read and
//                  contributes zero (the other weights are NOT renormalised).
//                  The distinct-expert best rank is computed from the ids the
//                  window actually holds, which the entry cap has already
//                  rewritten.
//
// `tail_rank = 0` disables tail skip and `entry_cap = 0` disables the cap, which
// together reproduce full routing exactly.
struct ApproximateRouteConfig {
    uint32_t tail_rank = 0;   // 0 = off; the archive accepts 1..9
    uint32_t entry_cap = 0;   // 0 = off; the archive accepts K < cap < rows
    uint32_t max_window = 8;  // archived bound: 8 verify rows
    bool rank_fold = false;
    bool enabled() const { return tail_rank != 0 || entry_cap != 0; }
    std::string label() const {
        if (!enabled()) return "full";
        return std::string("approximate-tail-") + std::to_string(tail_rank) +
               "-cap-" + std::to_string(entry_cap) + (rank_fold ? "-fold" : "");
    }
};

// Applies the archived entry cap + rank fold to a window of `rows` tokens, each
// carrying `k` routes in routing-rank order (`ids` and `weights` row-major).
// `cap <= k` and `cap >= rows*k` are no-ops, exactly as the archive returns
// early. Throws when the window is outside the archived bound or the layout is
// inconsistent. Returns how many entries were redirected.
uint32_t apply_entry_cap(int32_t* ids, float* weights, uint32_t rows, uint32_t k,
                         uint32_t cap, bool rank_fold);

// Applies tail skip to a window. `resident` reports whether an expert is already
// cache resident; the archive only skips an expert that would have been read.
// `ids`/`weights` are the window's routes; a skipped expert has its weight set to
// zero in every row, its ID left in place (so a later best-rank calculation still
// sees the route) and no renormalisation is applied to the others. `min_rank`
// receives the per-distinct-expert best rank when non-null. Returns the number of
// distinct experts skipped.
uint32_t apply_tail_skip(int32_t* ids, float* weights, uint32_t rows, uint32_t k,
                         uint32_t tail_rank,
                         const std::function<bool(uint32_t expert)>& resident,
                         std::vector<uint32_t>* min_rank = nullptr);

// One complete MoE sublayer: routed experts + sigmoid-gated shared expert.
// All projections use FP32 activations. CPU routing/aggregation are a bounded
// correctness path. This object needs exclusive use of ExpertCompute during
// evaluate. Both the GPU and ExpertCompute must outlive this object.
class MoeCompute {
public:
    MoeCompute(VulkanCompute&, ExpertCompute&, uint32_t layer, const MoeWeights&,
               const std::vector<std::shared_ptr<ReadSource>>&,
               size_t matrix_budget=8U<<20, uint32_t max_tokens=4);
    const float* evaluate(const float* token_major_input,uint32_t tokens);
    const std::vector<ExpertRoute>& routes() const { return routes_; }
    // Phase label for logical route records (0 prefill, 1 decode, 2 draft).
    void set_route_phase(uint32_t phase) { route_phase_ = phase & 3u; }
    // R14: the explicitly approximate policy. Off by default. When enabled it is
    // applied to every verify window this layer routes, in the archive's order:
    // entry cap (with optional rank fold) first, then tail skip over the rewritten
    // window. The label is published with the response so a measurement cannot be
    // mistaken for full-route parity.
    void set_approximate_routes(const ApproximateRouteConfig& config) { approximate_ = config; }
    // Evaluate every expert whose read has completed in one GPU submission
    // (up to ExpertCompute::kGroup) instead of one submission per expert.
    // Contributions are stored per (token, rank) and summed in rank order as
    // before, so the result is bit-identical.
    void set_group_experts(bool on) { group_experts_ = on; }
    // Decode prefetch: right after this layer's expert reads are queued, run
    // the next layer's router on this layer's input and queue reads for its
    // top `count` experts. Hints only change what is read early; every token
    // still computes exactly its routed experts. Requires grouped experts.
    void set_predict_next(MoeCompute* next, uint32_t count) { next_ = next; predict_count_ = count; }
    // This layer receives predictions: its routed demand cancels the queued
    // predictions that have not started, so stale hints never delay it.
    void set_prediction_target(bool on) { prediction_target_ = on; }
    // Wall seconds spent in each stage since the last take_stage_seconds():
    // router, shared expert, waiting for reads, expert GPU work, CPU work
    // (routing, grouping, contributions and the sum).
    enum Stage { router = 0, shared = 1, wait = 2, experts = 3, cpu = 4, stages = 5 };
    void take_stage_seconds(double* out) { for (int i = 0; i < stages; ++i) { out[i] += stage_s_[i]; stage_s_[i] = 0; } }
    const ApproximateRouteConfig& approximate_routes() const { return approximate_; }
    // Experts dropped by the approximate policy, for the response receipt.
    uint64_t approximate_dropped() const { return approximate_dropped_; }
    uint64_t tail_skipped() const { return tail_skipped_; }
private:
    VulkanCompute& gpu_;
    ExpertCompute& experts_;
    uint32_t layer_, hidden_, intermediate_, count_, top_k_, max_tokens_;
    std::unique_ptr<DenseCompute> router_, gate_, up_, down_;
    ComputeBuffer activation_, scratch_;
    std::vector<float> shared_gate_, shared_scale_, packed_input_, contributions_, result_;
    std::vector<uint32_t> route_id_;
    std::vector<ExpertRoute> routes_;
    uint32_t route_phase_ = 1;
    ApproximateRouteConfig approximate_;
    bool group_experts_ = false;
    MoeCompute* next_ = nullptr;
    uint32_t predict_count_ = 0;
    bool prediction_target_ = false;
    double stage_s_[5] = {0, 0, 0, 0, 0};
    std::vector<float> group_input_;
    uint64_t approximate_dropped_ = 0, tail_skipped_ = 0;
};
} // namespace ps5_native
