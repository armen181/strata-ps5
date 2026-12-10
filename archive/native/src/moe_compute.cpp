// SPDX-License-Identifier: MIT
#include "ps5_native/moe_compute.hpp"
#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); }
using StageClock = std::chrono::steady_clock;
double since(StageClock::time_point a) { return std::chrono::duration<double>(StageClock::now() - a).count(); }
float sigmoid(float x) { return x>=0 ? 1.f/(1.f+std::exp(-x)) : std::exp(x)/(1.f+std::exp(x)); }
}
std::vector<ExpertRoute> route_experts(const float* logits,uint32_t n,uint32_t k) {
    require(logits && n && n<=4096 && k && k<=64 && k<=n,"invalid expert routing geometry");
    float maximum=-INFINITY;
    for (uint32_t i=0;i<n;++i) {
        require(std::isfinite(logits[i]),"nonfinite expert router logit");maximum=std::max(maximum,logits[i]);
    }
    std::vector<double> exponential(n);double sum=0;
    for (uint32_t i=0;i<n;++i) { exponential[i]=std::exp(double(logits[i])-maximum);sum+=exponential[i]; }
    const float inverse=float(1.0/sum);
    std::vector<float> probabilities(n);
    for (uint32_t i=0;i<n;++i) probabilities[i]=float(exponential[i]*inverse);
    std::vector<uint32_t> indices(n);std::iota(indices.begin(),indices.end(),0u);
    std::partial_sort(indices.begin(),indices.begin()+k,indices.end(),[&](uint32_t a,uint32_t b) {
        return probabilities[a]>probabilities[b] || (probabilities[a]==probabilities[b] && a<b);
    });
    double selected=0;
    for (uint32_t i=0;i<k;++i) selected+=probabilities[indices[i]];
    selected=std::max(selected,0x1p-14);
    std::vector<ExpertRoute> result(k);
    for (uint32_t i=0;i<k;++i) result[i]={indices[i],float(probabilities[indices[i]]/selected)};
    return result;
}
uint32_t apply_entry_cap(int32_t* ids, float* weights, uint32_t rows, uint32_t k,
                         uint32_t cap, bool rank_fold) {
    require(ids && weights && rows && k, "invalid entry-cap window");
    const uint32_t n = rows * k;
    if (n <= k || cap <= k || cap >= n) return 0;
    // Archived bound: the kernel packs its verdicts into an 80-entry window.
    require(n <= 80, "entry cap is bounded to the archived 80-entry window");
    require(k == 10, "entry cap requires the archived top-10 geometry");
    std::vector<int32_t> original(ids, ids + n);
    std::vector<int32_t> verdict(n, -1);   // -1 pending, -2 kept, >=0 redirect target
    std::vector<int32_t> kept;
    kept.reserve(cap);
    for (uint32_t i = 0; i < k; ++i) kept.push_back(original[i]);
    for (uint32_t s = 0; s < cap - k; ++s) {
        int32_t best = -1;
        for (uint32_t j = k; j < n; ++j)
            if (verdict[j] == -1 && (best < 0 || weights[j] > weights[best])) best = int32_t(j);
        if (best < 0) break;
        verdict[size_t(best)] = -2;
        kept.push_back(original[size_t(best)]);
    }
    const uint32_t count = uint32_t(kept.size());
    require(count > 0, "entry cap kept nothing");
    // Each kept ID's carried rank: the minimum rank where the window holds it,
    // scanned over anchor entries and kept later entries only.
    std::vector<int32_t> ranks(count, 99);
    for (uint32_t q = 0; q < count; ++q) {
        for (uint32_t j = 0; j < n; ++j) {
            const bool carries = j < k || verdict[j] == -2;
            if (carries && original[j] == kept[q])
                ranks[q] = std::min(ranks[q], int32_t(j % k));
        }
    }
    int32_t fold = 0;
    uint32_t redirected = 0;
    for (uint32_t j = k; j < n; ++j) {
        if (verdict[j] != -1) continue;
        int32_t target = fold % int32_t(count);
        if (rank_fold) {
            for (uint32_t attempt = 0; attempt < count; ++attempt) {
                const uint32_t candidate = uint32_t((fold + int32_t(attempt)) % int32_t(count));
                if (ranks[candidate] <= int32_t(j % k)) { target = int32_t(candidate); break; }
            }
        }
        verdict[j] = target;
        fold = target + 1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (verdict[i] < 0) continue;
        ids[i] = kept[size_t(verdict[i])];
        weights[i] = 0.0f;
        ++redirected;
    }
    return redirected;
}

uint32_t apply_tail_skip(int32_t* ids, float* weights, uint32_t rows, uint32_t k,
                         uint32_t tail_rank,
                         const std::function<bool(uint32_t expert)>& resident,
                         std::vector<uint32_t>* min_rank) {
    require(ids && weights && rows && k, "invalid tail-skip window");
    if (!tail_rank) return 0;
    require(rows <= 8, "tail skip is bounded to the archived 8-row window");
    require(tail_rank < k, "tail rank must be below the top-k");
    const uint32_t n = rows * k;
    // Distinct experts in first-occurrence order, with their best rank.
    std::vector<uint32_t> distinct;
    std::vector<int32_t> best;
    for (uint32_t i = 0; i < n; ++i) {
        require(ids[i] >= 0, "tail skip saw an invalid expert ID");
        uint32_t q = 0;
        while (q < distinct.size() && distinct[q] != uint32_t(ids[i])) ++q;
        if (q == distinct.size()) {
            distinct.push_back(uint32_t(ids[i]));
            best.push_back(int32_t(i % k));
        } else {
            best[q] = std::min(best[q], int32_t(i % k));
        }
    }
    if (min_rank) *min_rank = std::vector<uint32_t>(best.begin(), best.end());
    std::vector<bool> skip(distinct.size(), false);
    uint32_t skipped = 0;
    for (size_t q = 0; q < distinct.size(); ++q) {
        if (best[q] < int32_t(tail_rank)) continue;
        if (resident && resident(distinct[q])) continue;   // a cache hit is not skipped
        skip[q] = true;
        ++skipped;
    }
    if (!skipped) return 0;
    // The skipped expert's every entry carries zero weight. The other weights are
    // not renormalised, which is the archived behaviour and changes the output.
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t q = 0;
        while (q < distinct.size() && distinct[q] != uint32_t(ids[i])) ++q;
        if (q < skip.size() && skip[q]) weights[i] = 0.0f;
    }
    return skipped;
}

MoeCompute::MoeCompute(VulkanCompute& gpu,ExpertCompute& experts,uint32_t layer,const MoeWeights& w,
                       const std::vector<std::shared_ptr<ReadSource>>& sources,size_t budget,uint32_t nt)
    : gpu_(gpu),experts_(experts),layer_(layer),hidden_(w.hidden),intermediate_(w.intermediate),count_(w.experts),
      top_k_(w.top_k),max_tokens_(nt),shared_gate_(w.shared_gate) {
    require(hidden_ && hidden_<=32768 && intermediate_ && intermediate_<=32768 && count_ && count_<=4096 &&
            top_k_ && top_k_<=64 && top_k_<=count_ && nt && nt<=32 && nt<=experts.max_tokens() &&
            uint64_t(nt)*top_k_*hidden_*4<=(256U<<20) && shared_gate_.size()==hidden_,"invalid MoE geometry/constants");
    const auto& p=experts.layer_plan(layer);
    require(p.experts==count_ && p.roles[0].columns==hidden_ && p.roles[0].rows==intermediate_,
            "MoE and streamed expert geometry differ");
    for (float v : shared_gate_) require(std::isfinite(v),"nonfinite shared expert scalar gate");
    auto make=[&](const ExpertSpan& s,uint32_t cols,uint32_t rows) {
        require(s.columns==cols && s.rows==rows && s.shard<sources.size(),"MoE projection shape/source mismatch");
        return std::make_unique<DenseCompute>(gpu,s,sources[s.shard],budget,nt);
    };
    router_=make(w.router,hidden_,count_);gate_=make(w.gate,hidden_,intermediate_);
    up_=make(w.up,hidden_,intermediate_);down_=make(w.down,intermediate_,hidden_);
    require(uint64_t(nt)*intermediate_*4<=(256U<<20),"MoE activation budget exceeds 256 MiB");
    activation_=gpu_.make_buffer(size_t(nt)*intermediate_*4);
    scratch_=gpu_.make_buffer(4);
    shared_scale_.resize(nt);
    packed_input_.resize(size_t(nt)*hidden_);result_.resize(size_t(nt)*hidden_);
    contributions_.resize(size_t(nt)*top_k_*hidden_);routes_.reserve(size_t(nt)*top_k_);
    route_id_.resize(size_t(nt)*top_k_);
}
const float* MoeCompute::evaluate(const float* x,uint32_t nt) {
    auto mark=StageClock::now();
    routes_.clear();require(x && nt && nt<=max_tokens_,"invalid MoE input/token count");
    for (size_t i=0;i<size_t(nt)*hidden_;++i) require(std::isfinite(x[i]),"nonfinite MoE input");
    stage_s_[Stage::cpu]+=since(mark); mark=StageClock::now();
    const float* logits=router_->evaluate(x,nt);
    stage_s_[Stage::router]+=since(mark); mark=StageClock::now();
    for (uint32_t t=0;t<nt;++t) {
        auto route=route_experts(logits+size_t(t)*count_,count_,top_k_);
        routes_.insert(routes_.end(),route.begin(),route.end());
    }
    // R14: the explicitly approximate policy, applied in the archive's order.
    // The policy only changes weights and (for the cap) redirects IDs; the
    // selected-expert set that the cache and reader see is what these arrays say.
    // The archived policy is defined on decode/verify windows of at most 8
    // rows. Prefill (phase 0, or any window wider than 8 rows) keeps the full
    // route; before, a 32-row prefill window made the policy throw.
    if (approximate_.enabled() && route_phase_ != 0 && nt <= 8) {
        std::vector<int32_t> ids(routes_.size());
        std::vector<float> weights(routes_.size());
        for (size_t i = 0; i < routes_.size(); ++i) {
            ids[i] = int32_t(routes_[i].expert);
            weights[i] = routes_[i].weight;
        }
        if (approximate_.entry_cap) {
            approximate_dropped_ += apply_entry_cap(ids.data(), weights.data(), nt, top_k_,
                                                    approximate_.entry_cap, approximate_.rank_fold);
        }
        if (approximate_.tail_rank) {
            // An expert already resident costs no read to avoid, so the archive
            // does not skip it; the same rule here keeps the cache meaningful.
            tail_skipped_ += apply_tail_skip(ids.data(), weights.data(), nt, top_k_,
                                             approximate_.tail_rank,
                                             [&](uint32_t expert) {
                                                 return experts_.stream().peek(layer_, expert) != nullptr;
                                             });
        }
        for (size_t i = 0; i < routes_.size(); ++i) {
            routes_[i].expert = uint32_t(ids[i] < 0 ? 0 : ids[i]);
            routes_[i].weight = weights[i];
        }
    }
    // Logical route capture happens once, here at routing, before any cache
    // lookup or read. A retried demand, a cache hit and a refused admission
    // therefore cannot add, drop or duplicate a route record.
    {
        // One record per routed (token, rank) of this window. Sizing this by
        // route_id_ (max_tokens * top_k) recorded 320 entries per decode step
        // instead of 10 (console receipt p01: 506,880 logical routes for 78 tokens).
        std::vector<uint32_t> experts(size_t(nt) * top_k_);
        for (size_t t = 0; t < nt; ++t)
            for (uint32_t r = 0; r < top_k_; ++r) experts[t * top_k_ + r] = routes_[t * top_k_ + r].expert;
        experts_.stream().record_routes(layer_, experts.data(), uint32_t(experts.size()), route_phase_);
    }
    // Group tokens by expert: each selected expert is read once for this window.
    // Store contributions by routing rank so the final sum preserves top-k order.
    struct Member { uint32_t token,rank; };
    struct Job { uint32_t expert;std::vector<Member> members;std::future<ExpertLease> future; };
    std::vector<Job> jobs;
    // A failed read/GPU call must drain this window's admitted work before a
    // caller retries. Otherwise old asynchronous reads could occupy every slot.
    struct Drain {
        std::vector<Job>& jobs;
        ~Drain() { for (auto& job : jobs) if (job.future.valid()) {
            try { auto lease=job.future.get(); } catch (...) { }
        } }
    } drain{jobs};
    // A zero-weight entry contributes nothing, so it must not cost a read. The
    // approximate policy produces exactly those entries (a redirected cap slot
    // and a tail-skipped expert), and the archive does not read them either. The
    // slot is zeroed here so a reused contribution buffer cannot carry the
    // previous token's value.
    for (uint32_t t=0;t<nt;++t) for (uint32_t r=0;r<top_k_;++r) {
        const auto entry=size_t(t)*top_k_+r;
        if (routes_[entry].weight != 0) continue;
        std::fill(contributions_.begin()+entry*hidden_, contributions_.begin()+(entry+1)*hidden_, 0.0f);
    }
    for (uint32_t e=0;e<count_;++e) {
        Job job{e,{}, {}};
        for (uint32_t t=0;t<nt;++t) for (uint32_t r=0;r<top_k_;++r) {
            const auto& route = routes_[size_t(t)*top_k_+r];
            if (route.weight == 0 || route.expert != e) continue;
            job.members.push_back({t,r});
        }
        if (!job.members.empty()) jobs.push_back(std::move(job));
    }
    size_t submitted=0;
    auto admit=[&]() {
        while (submitted<jobs.size() && experts_.stream().try_submit(layer_,jobs[submitted].expert,jobs[submitted].future))
            ++submitted;
    };
    // Grouped mode tracks admission per job: an expert a prediction is still
    // reading is refused as a pending join and admitted (as a hit) once the
    // read has finished, without holding back the jobs after it.
    std::vector<char> admitted, done;
    auto admit_all=[&]() {
        for (size_t j=0;j<jobs.size();++j) {
            if (done[j] || admitted[j]) continue;
            if (experts_.stream().try_submit(layer_,jobs[j].expert,jobs[j].future)) admitted[j]=1;
        }
    };
    if (group_experts_) {
        admitted.assign(jobs.size(),0); done.assign(jobs.size(),0);
        if (prediction_target_ && nt==1 && route_phase_!=0) experts_.stream().cancel_predictions();
        admit_all();
    } else {
        admit();require(submitted>0,"MoE requires exclusive expert stream admission");
    }
    const bool predicting=next_ && predict_count_ && nt==1 && route_phase_!=0;
    auto predict_from=[&](const float* guess_logits) {
        // Prefetch for the next layer, queued after this layer's demand reads.
        const auto guess=route_experts(guess_logits,next_->count_,std::min(predict_count_,next_->top_k_*3));
        std::vector<uint32_t> ids; ids.reserve(guess.size());
        for (const auto& g : guess) ids.push_back(g.expert);
        (void)experts_.stream().predict(next_->layer_,ids.data(),uint32_t(ids.size()));
    };
    // The shared expert (gate, up, SiLU*up, down) and the next layer's router
    // all read x or each other on the device: one submission when resident.
    const bool batched_shared=gate_->batchable() && up_->batchable() && down_->batchable() &&
                              (!predicting || next_->router_->batchable());
    const float* shared=nullptr;
    if (batched_shared) {
        auto& in=gate_->input_buffer();
        std::memcpy(in.data(),x,size_t(nt)*hidden_*4);
        OperatorParams act;act.width=intermediate_;act.tokens=nt;act.mode=0;
        std::vector<VulkanCompute::OperatorCall> calls;
        if (predicting) calls.push_back(next_->router_->call(in,1));
        calls.push_back(gate_->call(in,nt));
        calls.push_back(up_->call(in,nt));
        calls.push_back({Operator::elementwise,{&gate_->output_buffer(),&up_->output_buffer(),&activation_,&scratch_},act});
        calls.push_back(down_->call(activation_,nt));
        gpu_.dispatch_batch(calls);
        if (predicting) predict_from(next_->router_->output());
        shared=down_->output();
    } else if (predicting) {
        predict_from(next_->router_->evaluate(x,1));
    }
    stage_s_[Stage::cpu]+=since(mark); mark=StageClock::now();
    // The first SSD reads overlap the shared expert's GPU projections. Gate
    // and up stay on device: one elementwise SiLU(gate)*up dispatch feeds the
    // down projection directly from its mapped output.
    if (!batched_shared) {
        (void)gate_->evaluate(x,nt);(void)up_->evaluate(x,nt);
        OperatorParams act;act.width=intermediate_;act.tokens=nt;act.mode=0;
        gpu_.dispatch(Operator::elementwise,
                      {&gate_->output_buffer(),&up_->output_buffer(),&activation_,&scratch_},act);
        shared=down_->evaluate_buffer(activation_,nt);
    }
    for (uint32_t t=0;t<nt;++t) {
        float dot=0;
        for (uint32_t d=0;d<hidden_;++d) dot+=x[size_t(t)*hidden_+d]*shared_gate_[d];
        shared_scale_[t]=sigmoid(dot);
    }
    stage_s_[Stage::shared]+=since(mark); mark=StageClock::now();
    if (group_experts_) {
        constexpr size_t G = ExpertCompute::kGroup;
        if (group_input_.size() < G * size_t(max_tokens_) * hidden_) group_input_.resize(G * size_t(max_tokens_) * hidden_);
        size_t remaining = jobs.size();
        uint32_t stalls = 0;
        std::vector<size_t> pick;
        std::vector<ExpertLease> leases;
        pick.reserve(G); leases.reserve(G);
        while (remaining) {
            size_t cursor = SIZE_MAX;
            for (size_t j = 0; j < jobs.size(); ++j) if (admitted[j] && !done[j]) { cursor = j; break; }
            if (cursor == SIZE_MAX) {
                // Nothing admitted is left: the next job is being read by a
                // prediction (or its read finished a moment ago). Wait for any
                // read in flight, then retry; only repeated refusals with no
                // read in flight are a real lack of slots.
                size_t pending = SIZE_MAX;
                for (size_t j = 0; j < jobs.size(); ++j) if (!done[j] && !admitted[j]) { pending = j; break; }
                require(pending != SIZE_MAX, "MoE grouping lost a job");
                mark=StageClock::now();
                if (experts_.stream().is_loading(layer_, jobs[pending].expert)) {
                    experts_.stream().wait_loaded(layer_, jobs[pending].expert);
                    stalls = 0;
                } else {
                    require(++stalls < 10000, "MoE expert admission unavailable; stream is shared");
                    std::this_thread::yield();
                }
                stage_s_[Stage::wait]+=since(mark);
                admit_all();
                continue;
            }
            pick.assign(1, cursor);
            mark=StageClock::now();
            jobs[cursor].future.wait();
            stage_s_[Stage::wait]+=since(mark); mark=StageClock::now();
            for (size_t j = cursor + 1; j < jobs.size() && pick.size() < G; ++j)
                if (admitted[j] && !done[j] && jobs[j].future.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
                    pick.push_back(j);
            leases.clear();
            for (size_t j : pick) leases.push_back(jobs[j].future.get());
            const ExpertLease* lease_ptrs[G];
            const float* inputs[G];
            const float* outputs[G];
            uint32_t counts[G];
            for (size_t g = 0; g < pick.size(); ++g) {
                const auto& members = jobs[pick[g]].members;
                float* dst = group_input_.data() + g * size_t(max_tokens_) * hidden_;
                for (size_t i = 0; i < members.size(); ++i)
                    std::memcpy(dst + i * hidden_, x + size_t(members[i].token) * hidden_, size_t(hidden_) * 4);
                lease_ptrs[g] = &leases[g];
                inputs[g] = dst;
                counts[g] = uint32_t(members.size());
            }
            stage_s_[Stage::cpu]+=since(mark); mark=StageClock::now();
            experts_.evaluate_group(lease_ptrs, inputs, counts, pick.size(), outputs);
            stage_s_[Stage::experts]+=since(mark); mark=StageClock::now();
            for (size_t g = 0; g < pick.size(); ++g) {
                const auto& members = jobs[pick[g]].members;
                for (size_t i = 0; i < members.size(); ++i) {
                    const auto entry = size_t(members[i].token) * top_k_ + members[i].rank;
                    for (uint32_t d = 0; d < hidden_; ++d)
                        contributions_[entry * hidden_ + d] = outputs[g][i * hidden_ + d] * routes_[entry].weight;
                }
                done[pick[g]] = 1;
                --remaining;
            }
            leases.clear();   // release the held slots before admission
            admit_all();
            stage_s_[Stage::cpu]+=since(mark);
        }
    } else
    for (size_t j=0;j<jobs.size();++j) {
        require(j<submitted,"MoE expert admission unavailable; stream is shared");
        {
            mark=StageClock::now();
            auto lease=jobs[j].future.get();
            stage_s_[Stage::wait]+=since(mark); mark=StageClock::now();
            const auto& members=jobs[j].members;
            for (size_t i=0;i<members.size();++i)
                std::memcpy(packed_input_.data()+i*hidden_,x+size_t(members[i].token)*hidden_,size_t(hidden_)*4);
            const float* output=experts_.evaluate(lease,packed_input_.data(),uint32_t(members.size()));
            stage_s_[Stage::experts]+=since(mark); mark=StageClock::now();
            for (size_t i=0;i<members.size();++i) {
                const auto entry=size_t(members[i].token)*top_k_+members[i].rank;
                for (uint32_t d=0;d<hidden_;++d) contributions_[entry*hidden_+d]=output[i*hidden_+d]*routes_[entry].weight;
            }
        } // Release the held slot before admission, including with one slot.
        admit();
        stage_s_[Stage::cpu]+=since(mark);
    }
    mark=StageClock::now();
    for (uint32_t t=0;t<nt;++t) for (uint32_t d=0;d<hidden_;++d) {
        float sum=0;
        for (uint32_t r=0;r<top_k_;++r) sum+=contributions_[(size_t(t)*top_k_+r)*hidden_+d];
        result_[size_t(t)*hidden_+d]=sum+shared[size_t(t)*hidden_+d]*shared_scale_[t];
        require(std::isfinite(result_[size_t(t)*hidden_+d]),"nonfinite MoE output");
    }
    stage_s_[Stage::cpu]+=since(mark);
    return result_.data();
}
} // namespace ps5_native
