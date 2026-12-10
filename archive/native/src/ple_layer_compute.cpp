// SPDX-License-Identifier: MIT
#include "ps5_native/ple_layer_compute.hpp"
#include "ps5_native/snapshot.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ps5_native {
namespace { void require(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); } }
PleLayerCompute::PleLayerCompute(VulkanCompute& gpu,const PleWeights& w,
    const std::vector<std::shared_ptr<ReadSource>>& sources,size_t matrix_budget,size_t state_budget,uint32_t nt,
    bool cache_rows,bool gpu_state)
    : config_(w.config),max_tokens_(nt),hash_(w.config),state_(w.config,w.constants,state_budget) {
    const auto& c=config_;const uint32_t channels=c.hidden*c.streams;
    require(nt && nt<=32,"invalid PLE layer window");
    require(w.table.shard<sources.size() && w.table.columns==c.head_dimension,"invalid PLE table source/width");
    for (uint32_t h=0;h<c.heads();++h)
        require(uint64_t(c.offsets[h])+c.vocab_sizes[h]<=w.table.rows,"PLE head range outside table");
    if (gpu_state)
        gpu_state_=std::make_unique<PleStateGpu>(gpu,w.config,w.constants,state_budget);
    table_=std::make_unique<PleTable>(w.table,sources[w.table.shard],nt*c.heads(),16U<<20,cache_rows);
    auto make=[&](const ExpertSpan& span,uint32_t rows) {
        require(span.columns==c.hidden && span.rows==rows && span.shard<sources.size(),"invalid PLE projection shape/source");
        return std::make_unique<DenseCompute>(gpu,span,sources[span.shard],matrix_budget,nt);
    };
    key_=make(w.key,channels);value_=make(w.value,c.hidden);
    rows_.resize(size_t(nt)*c.heads());output_.resize(size_t(nt)*channels);
}
void PleLayerCompute::reset() {
    hash_.reset();state_.reset();valid_=true;
    if (gpu_state_) { gpu_state_->reset();state_.mirror_metadata(0,true); }
}
const float* PleLayerCompute::evaluate(const int32_t* tokens,const float* hidden,uint32_t nt) {
    require(valid(),"PLE layer requires reset after failure");require(tokens && hidden && nt && nt<=max_tokens_,"invalid PLE layer input");
    const auto& c=config_;const size_t channels=size_t(c.hidden)*c.streams;
    for (uint32_t t=0;t<nt;++t) require(tokens[t]>=0 && uint32_t(tokens[t])<c.vocabulary,"invalid PLE layer token ID");
    for (size_t i=0;i<size_t(nt)*channels;++i) require(std::isfinite(hidden[i]),"nonfinite PLE layer input");
    try {
        for (uint32_t t=0;t<nt;++t) {
            const auto& rows=hash_.step(tokens[t]);std::memcpy(rows_.data()+size_t(t)*c.heads(),rows.data(),rows.size()*4);
        }
        const float* embedding=table_->gather(rows_.data(),nt*c.heads());
        const float* key=key_->evaluate(embedding,nt);const float* value=value_->evaluate(embedding,nt);
        for (uint32_t t=0;t<nt;++t) {
            if (gpu_state_) {
                const float* y=gpu_state_->step(hidden+size_t(t)*channels,key+size_t(t)*channels,
                                                value+size_t(t)*c.hidden);
                state_.mirror_metadata(gpu_state_->size(),gpu_state_->valid());
                std::memcpy(output_.data()+size_t(t)*channels,y,channels*4);
            } else {
                const float* y=state_.step(hidden+size_t(t)*channels,key+size_t(t)*channels,value+size_t(t)*c.hidden);
                std::memcpy(output_.data()+size_t(t)*channels,y,channels*4);
            }
        }
        return output_.data();
    } catch (...) { valid_=false;state_.invalidate();if (gpu_state_) gpu_state_->invalidate();throw; }
}
uint64_t PleLayerCompute::checkpoint_bytes() const {
    // The layer blob wraps the hash history and the state blob, each with a
    // 4-byte length, plus the version, flags and trailing validity byte.
    const uint64_t hash_bytes = hash_.snapshot().size();
    const uint64_t state_bytes = gpu_state_ ? gpu_state_->checkpoint_bytes() : state_.checkpoint_bytes();
    return 8 + 4 + hash_bytes + 4 + state_bytes + 1;
}
std::vector<uint8_t> PleLayerCompute::snapshot() const {
    const auto hash=hash_.snapshot();
    const auto state=gpu_state_ ? gpu_state_->snapshot() : state_.snapshot();
    SnapshotWriter w;
    w.u32(0x504c4131); w.u32(1); w.u32(uint32_t(hash.size())); w.raw(hash.data(),hash.size());
    w.u32(uint32_t(state.size())); w.raw(state.data(),state.size());
    w.boolean(valid_);
    return w.finish();
}
void PleLayerCompute::restore(const std::vector<uint8_t>& data) {
    SnapshotReader r(data);
    if (r.u32()!=0x504c4131 || r.u32()!=1) throw std::runtime_error("unknown PLE layer snapshot");
    const uint32_t hash_bytes=r.u32();
    std::vector<uint8_t> hash(hash_bytes);
    r.raw(hash.data(),hash.size());
    hash_.restore(hash);
    const uint32_t state_bytes=r.u32();
    std::vector<uint8_t> state(state_bytes);
    r.raw(state.data(),state.size());
    if (gpu_state_) {
        gpu_state_->restore(state);
        state_.mirror_metadata(gpu_state_->size(),gpu_state_->valid());
    } else {
        state_.restore(state);
    }
    valid_=r.boolean();
    r.end();
}
} // namespace ps5_native
