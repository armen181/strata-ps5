// SPDX-License-Identifier: MIT
#include "ps5_native/qsa_state.hpp"
#include "ps5_native/snapshot.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok,const char* msg) { if (!ok) throw std::runtime_error(msg); }
float sigmoid(float x) { return x>=0 ? 1.f/(1.f+std::exp(-x)) : std::exp(x)/(1.f+std::exp(x)); }
void finite(const float* data,size_t n) {
    require(data,"missing QSA projection");
    for (size_t i=0;i<n;++i) require(std::isfinite(data[i]),"nonfinite QSA projection");
}
}
size_t qsa_state_buffer_bytes(const QsaConfig& c) {
    const size_t kv=size_t(c.kv_heads)*c.dimension,q=size_t(c.heads)*c.dimension;
    const size_t blocks=c.context/c.block+1,iq=size_t(c.index_heads)*c.index_dimension;
    const uint64_t floats=2*uint64_t(c.context)*kv+uint64_t(blocks)*c.index_dimension+
        uint64_t(c.block)*c.index_dimension+c.index_dimension+2*q+kv+iq+c.context+blocks+
        2*uint64_t(c.dimension)+2*uint64_t(c.index_dimension);
    const uint64_t bytes=floats*4+(uint64_t(c.index_dimension)+c.context)*8+uint64_t(c.context)*4;
    if (bytes > SIZE_MAX) throw std::runtime_error("QSA buffer footprint overflow");
    return size_t(bytes);
}
QsaState::QsaState(const QsaConfig& c,const QsaNorms& w,size_t budget) : config_(c) {
    require(c.heads && c.heads<=128 && c.kv_heads && c.kv_heads<=64 && c.heads%c.kv_heads==0 &&
            c.dimension && c.dimension<=1024 && c.index_heads && c.index_heads<=32 && c.index_dimension && c.index_dimension<=1024 &&
            c.rotated && c.rotated%2==0 && c.rotated<=c.dimension && c.rotated<=c.index_dimension &&
            c.block>=2 && c.block<=64 && c.top_k && c.top_k<=32768 && c.context && c.context<=131072 &&
            std::isfinite(c.epsilon) && c.epsilon>0 && std::isfinite(c.rope_base) && c.rope_base>1 &&
            std::isfinite(c.attention_scale) && c.attention_scale>=0,"invalid QSA configuration");
    require(w.query.size()==c.dimension && w.key.size()==c.dimension &&
            w.index_query.size()==c.index_dimension && w.index_key.size()==c.index_dimension,"QSA norm shape mismatch");
    for (const auto* v : {&w.query,&w.key,&w.index_query,&w.index_key}) finite(v->data(),v->size());
    const size_t kv=size_t(c.kv_heads)*c.dimension,q=size_t(c.heads)*c.dimension;
    const size_t blocks=c.context/c.block+1,iq=size_t(c.index_heads)*c.index_dimension;
    const uint64_t bytes=qsa_state_buffer_bytes(c);
    require(budget && budget<=(1U<<30) && bytes<=budget,"QSA buffers exceed explicit budget");
    buffer_bytes_=size_t(bytes);norms_=w;
    keys_.resize(size_t(c.context)*kv);values_.resize(keys_.size());pooled_.resize(blocks*c.index_dimension);
    raw_block_.resize(size_t(c.block)*c.index_dimension);spare_.resize(c.index_dimension);
    query_.resize(q);key_.resize(kv);index_query_.resize(iq);output_.resize(q);
    gate_.resize(q);current_value_.resize(kv);
    scores_.resize(c.context);block_scores_.resize(blocks);pooled_mean_.resize(c.index_dimension);
    attention_scores_.resize(c.context);selected_.reserve(c.context);
}
void QsaState::reset(uint32_t base) {
    require(uint64_t(base)+config_.context<=INT32_MAX,"QSA absolute position range exceeds int32");
    cells_=0;base_=base;valid_=true;selected_.clear();block_scores_total_=0;
    // Every active cache cell/pool row is overwritten before it is read again.
    // Clearing an entire context on every reset would add needless memory work.
}
void QsaState::require_result() const { require(valid_ && cells_,"QSA result unavailable; reset required after failure"); }
const std::vector<uint32_t>& QsaState::selected() const { require_result();return selected_; }
const float* QsaState::cell_scores() const { require_result();return scores_.data(); }
const float* QsaState::keys() const { require_result();return keys_.data(); }
const float* QsaState::values() const { require_result();return values_.data(); }
const float* QsaState::pooled_keys() const { require_result();return pooled_.data(); }
namespace {
// Snapshot framing shared by snapshot(), snapshot_bytes() and restore(): magic,
// version, seven geometry words, cells, base, one boolean byte. Version 2
// serializes only the active prefix.
constexpr uint32_t kSnapshotMagic = 0x51534131;
constexpr uint32_t kSnapshotVersion = 2;
constexpr size_t kSnapshotHeaderBytes = 4 * (2 + 7 + 2) + 1;
} // namespace

size_t QsaState::snapshot_bytes() const {
    const auto& c=config_;
    const size_t kv=size_t(c.kv_heads)*c.dimension;
    const size_t complete=cells_/c.block;
    return kSnapshotHeaderBytes + size_t(cells_)*kv*4*2 +
           complete*size_t(c.index_dimension)*4 +
           size_t(c.block)*c.index_dimension*4 + size_t(c.index_dimension)*4;
}

std::vector<uint8_t> QsaState::snapshot() const {
    SnapshotWriter w;
    w.u32(kSnapshotMagic); w.u32(kSnapshotVersion);
    const auto& c=config_;
    w.u32(c.heads); w.u32(c.kv_heads); w.u32(c.dimension); w.u32(c.index_heads);
    w.u32(c.index_dimension); w.u32(c.block); w.u32(c.context);
    w.u32(cells_); w.u32(base_); w.boolean(valid_);
    // Only what a restore reads: the cells that exist and the pooled rows of the
    // blocks that completed. Scratch (selection, scores, the query row) is not
    // serialized.
    const size_t kv=size_t(c.kv_heads)*c.dimension;
    const size_t complete=cells_/c.block;
    w.raw(keys_.data(), size_t(cells_)*kv*4);
    w.raw(values_.data(), size_t(cells_)*kv*4);
    w.raw(pooled_.data(), complete*size_t(c.index_dimension)*4);
    w.raw(raw_block_.data(), raw_block_.size()*4);
    w.raw(spare_.data(), spare_.size()*4);
    return w.finish();
}
QsaWindowState QsaState::window_state() const {
    QsaWindowState state;
    state.cells=cells_;state.base=base_;state.valid=valid_;
    state.raw_block=raw_block_;state.spare=spare_;
    return state;
}
void QsaState::restore_window(const QsaWindowState& state) {
    if (state.cells>config_.context || raw_block_.size()!=state.raw_block.size() ||
        spare_.size()!=state.spare.size())
        throw std::runtime_error("QSA window state shape differs");
    cells_=state.cells;base_=state.base;valid_=state.valid;
    raw_block_=state.raw_block;spare_=state.spare;selected_.clear();block_scores_total_=0;
}
void QsaState::restore(const std::vector<uint8_t>& data) {
    SnapshotReader r(data);
    if (r.u32() != kSnapshotMagic || r.u32() != kSnapshotVersion)
        throw std::runtime_error("unknown QSA snapshot");
    const auto& c=config_;
    if (r.u32()!=c.heads || r.u32()!=c.kv_heads || r.u32()!=c.dimension || r.u32()!=c.index_heads ||
        r.u32()!=c.index_dimension || r.u32()!=c.block || r.u32()!=c.context)
        throw std::runtime_error("QSA snapshot geometry differs");
    const uint32_t cells=r.u32(), base=r.u32();
    const bool valid=r.boolean();
    if (cells>c.context || uint64_t(base)+cells>INT32_MAX) throw std::runtime_error("QSA snapshot position is invalid");
    const size_t kv=size_t(c.kv_heads)*c.dimension;
    const size_t blocks=c.context/c.block+1;
    if (keys_.size()!=size_t(c.context)*kv || values_.size()!=keys_.size() ||
        pooled_.size()!=blocks*c.index_dimension || raw_block_.size()!=size_t(c.block)*c.index_dimension ||
        spare_.size()!=c.index_dimension)
        throw std::runtime_error("QSA snapshot shape differs");
    const size_t complete=cells/c.block;
    if (data.size() != kSnapshotHeaderBytes + size_t(cells)*kv*4*2 +
                            complete*size_t(c.index_dimension)*4 +
                            size_t(c.block)*c.index_dimension*4 + size_t(c.index_dimension)*4)
        throw std::runtime_error("QSA snapshot size differs from its cells");
    r.raw(keys_.data(), size_t(cells)*kv*4);
    r.raw(values_.data(), size_t(cells)*kv*4);
    r.raw(pooled_.data(), complete*size_t(c.index_dimension)*4);
    r.raw(raw_block_.data(), raw_block_.size()*4);
    r.raw(spare_.data(), spare_.size()*4);
    r.end();
    cells_=cells;base_=base;valid_=valid;selected_.clear();block_scores_total_=0;
}
void QsaState::normalize(const float* x,const std::vector<float>& gamma,float* out,uint32_t n) const {
    double square=0;for (uint32_t d=0;d<n;++d) square+=double(x[d])*x[d];
    const double inv=1.0/std::sqrt(square/n+config_.epsilon);
    for (uint32_t d=0;d<n;++d) {
        out[d]=float(double(x[d])*inv*gamma[d]);require(std::isfinite(out[d]),"nonfinite QSA normalized value");
    }
}
void QsaState::rotate(float* x,uint32_t dimension,uint32_t pos) const {
    require(config_.rotated<=dimension,"QSA rotation exceeds row");
    const uint32_t half=config_.rotated/2;
    for (uint32_t d=0;d<half;++d) {
        const double angle=double(pos)*std::pow(config_.rope_base,-2.0*d/config_.rotated);
        const float cosine=float(std::cos(angle)),sine=float(std::sin(angle));
        const float a=x[d],b=x[d+half];x[d]=a*cosine-b*sine;x[d+half]=a*sine+b*cosine;
        require(std::isfinite(x[d]) && std::isfinite(x[d+half]),"nonfinite QSA rotated value");
    }
}
void QsaState::prepare(const float* full,const float* k,const float* v,const float* iq,const float* raw) {
    prepare_cache(full,k,v,iq,raw);
    select_cpu();
}
bool QsaState::prepare_cache(const float* full,const float* k,const float* v,const float* iq,const float* raw,
                             bool defer_pooling) {
    const auto& c=config_;
    require(valid_,"QSA sequence requires reset after failure");require(cells_<c.context,"QSA context capacity exhausted");
    const size_t q=size_t(c.heads)*c.dimension,kv=size_t(c.kv_heads)*c.dimension;
    finite(full,2*q);finite(k,kv);finite(iq,size_t(c.index_heads)*c.index_dimension);
    try {
        const uint32_t pos=base_+cells_;
        for (uint32_t h=0;h<c.heads;++h) {
            auto* row=query_.data()+size_t(h)*c.dimension;
            normalize(full+size_t(h)*2*c.dimension,norms_.query,row,c.dimension);rotate(row,c.dimension,pos);
            std::memcpy(gate_.data()+size_t(h)*c.dimension,
                        full+size_t(h)*2*c.dimension+c.dimension,size_t(c.dimension)*4);
        }
        for (uint32_t h=0;h<c.kv_heads;++h) {
            auto* row=key_.data()+size_t(h)*c.dimension;
            normalize(k+size_t(h)*c.dimension,norms_.key,row,c.dimension);rotate(row,c.dimension,pos);
        }
        for (uint32_t h=0;h<c.index_heads;++h) {
            auto* row=index_query_.data()+size_t(h)*c.index_dimension;
            normalize(iq+size_t(h)*c.index_dimension,norms_.index_query,row,c.index_dimension);rotate(row,c.index_dimension,pos);
        }
    } catch (...) { valid_=false;throw; }
    if (defer_pooling) return append_cache_cell(v,raw);
    append_and_pool(v,raw);
    return false;
}
bool QsaState::prepare_cache_normed(const float* query,const float* key,const float* index_query,
                                    const float* q_gate,const float* value,const float* raw_index_key,
                                    bool defer_pooling) {
    const auto& c=config_;
    require(valid_ && query && key && index_query && q_gate,"invalid GPU-normalized QSA cache input");
    require(cells_<c.context,"QSA context capacity exhausted");
    const size_t q=size_t(c.heads)*c.dimension,kv=size_t(c.kv_heads)*c.dimension;
    finite(query,q);finite(key,kv);finite(index_query,size_t(c.index_heads)*c.index_dimension);
    try {
        std::memcpy(query_.data(),query,q*4);
        std::memcpy(key_.data(),key,kv*4);
        std::memcpy(index_query_.data(),index_query,size_t(c.index_heads)*c.index_dimension*4);
        for (uint32_t h=0;h<c.heads;++h) {
            const float* gate=q_gate+size_t(h)*2*c.dimension+c.dimension;
            finite(gate,c.dimension);
            std::memcpy(gate_.data()+size_t(h)*c.dimension,gate,size_t(c.dimension)*4);
        }
    } catch (...) { valid_=false;throw; }
    if (defer_pooling) return append_cache_cell(value,raw_index_key);
    append_and_pool(value,raw_index_key);
    return false;
}
bool QsaState::append_cache_cell(const float* v,const float* raw) {
    const auto& c=config_;
    require(valid_ && v && raw,"invalid QSA cache append");
    require(cells_<c.context,"QSA context capacity exhausted");
    const size_t kv=size_t(c.kv_heads)*c.dimension;
    finite(v,kv);finite(raw,c.index_dimension);
    pooled_updated_=false;
    try {
        const uint32_t n=cells_+1,complete=n/c.block;
        std::memcpy(keys_.data()+size_t(cells_)*kv,key_.data(),kv*4);
        std::memcpy(values_.data()+size_t(cells_)*kv,v,kv*4);
        std::memcpy(current_value_.data(),v,kv*4);
        if (!cells_) normalize(raw,norms_.index_key,spare_.data(),c.index_dimension);
        std::memcpy(raw_block_.data()+size_t(cells_%c.block)*c.index_dimension,raw,size_t(c.index_dimension)*4);
        cells_=n;
        return n%c.block==0 && complete>0;
    } catch (...) { valid_=false;throw; }
}
void QsaState::pool_cpu() {
    const auto& c=config_;
    require(valid_ && cells_ && cells_%c.block==0,"QSA CPU pooling requires a completed block");
    try {
        const uint32_t complete=cells_/c.block;
        double square=0;
        for (uint32_t d=0;d<c.index_dimension;++d) {
            double sum=0;for (uint32_t j=0;j<c.block;++j) sum+=raw_block_[size_t(j)*c.index_dimension+d];
            pooled_mean_[d]=sum/c.block;square+=pooled_mean_[d]*pooled_mean_[d];
        }
        const double inv=1/std::sqrt(square/c.index_dimension+c.epsilon);
        auto* pool=pooled_.data()+size_t(complete-1)*c.index_dimension;
        for (uint32_t d=0;d<c.index_dimension;++d) {
            pool[d]=float(pooled_mean_[d]*inv*norms_.index_key[d]);require(std::isfinite(pool[d]),"nonfinite QSA pooled value");
        }
        rotate(pool,c.index_dimension,base_+(complete-1)*c.block);
        pooled_update_index_=complete-1;pooled_updated_=true;
    } catch (...) { valid_=false;throw; }
}
void QsaState::install_pooled_row(const float* row) {
    const auto& c=config_;
    require(valid_ && row && cells_ && cells_%c.block==0,"invalid QSA pooled row install");
    try {
        finite(row,c.index_dimension);
        const uint32_t index=cells_/c.block-1;
        std::memcpy(pooled_.data()+size_t(index)*c.index_dimension,row,size_t(c.index_dimension)*4);
        pooled_update_index_=index;pooled_updated_=true;
    } catch (...) { valid_=false;throw; }
}
void QsaState::append_and_pool(const float* v,const float* raw) {
    if (append_cache_cell(v,raw)) pool_cpu();
}
void QsaState::select_cpu() {
    const auto& c=config_;
    require(valid_ && cells_,"QSA selection requires a prepared position");
    const uint32_t total=total_blocks();
    try {
        for (uint32_t b=0;b<total;++b) {
            const float* pool=b<complete_blocks() ? pooled_.data()+size_t(b)*c.index_dimension : spare_.data();
            double score=0;
            for (uint32_t h=0;h<c.index_heads;++h) {
                double dot=0;for (uint32_t d=0;d<c.index_dimension;++d) dot+=double(pool[d])*index_query_[size_t(h)*c.index_dimension+d];
                score+=std::max(0.0,dot);
            }
            block_scores_[b]=float(score);
            if (b==complete_blocks()) block_scores_[b]+=1e9f;
            require(std::isfinite(block_scores_[b]),"nonfinite QSA index score");
        }
        select_from_scores(block_scores_.data(),total);
    } catch (...) { valid_=false;throw; }
}
void QsaState::select_from_scores(const float* block_scores,uint32_t total) {
    const auto& c=config_;
    install_block_scores(block_scores,total);
    for (uint32_t j=0;j<cells_;++j) scores_[j]=block_scores_[j/c.block];
    const uint32_t width=std::min(cells_,c.top_k+c.block-1);
    // Scores are block-constant, so select blocks first and expand their cells
    // in index order. This is equivalent to the old per-cell partial sort and
    // touches ~block times fewer elements.
    std::vector<uint32_t> order(total);std::iota(order.begin(),order.end(),0u);
    const uint32_t need=std::min(total,width/c.block+2);
    std::partial_sort(order.begin(),order.begin()+need,order.end(),[&](uint32_t a,uint32_t b) {
        return block_scores_[a]>block_scores_[b] || (block_scores_[a]==block_scores_[b] && a<b);
    });
    selected_.clear();selected_.reserve(width);
    for (uint32_t index : order) {
        if (selected_.size()>=width) break;
        const uint32_t first=index*c.block;
        const uint32_t count=std::min(c.block,cells_-first);
        for (uint32_t j=0;j<count && selected_.size()<width;++j) selected_.push_back(first+j);
    }
    std::sort(selected_.begin(),selected_.end());
}
void QsaState::install_block_scores(const float* block_scores,uint32_t total) {
    require(valid_ && cells_ && block_scores,"QSA selection requires scores");
    require(total==total_blocks() && total<=block_scores_.size(),"QSA score count differs from the cache");
    for (uint32_t b=0;b<total;++b) {
        block_scores_[b]=block_scores[b];
        require(std::isfinite(block_scores_[b]),"nonfinite QSA index score");
    }
    block_scores_total_=total;
}
void QsaState::select_from_block_order(const uint32_t* order,uint32_t count) {
    const auto& c=config_;
    require(valid_ && cells_ && order,"QSA selection requires a block order");
    const uint32_t total=total_blocks();
    require(total==block_scores_total_ && total<=block_scores_.size(),
            "QSA block order requires current block scores");
    const uint32_t width=std::min(cells_,c.top_k+c.block-1);
    const uint32_t need=std::min(total,width/c.block+2);
    require(count>=need && count<=total,"QSA block order does not cover the selection");
    for (uint32_t j=0;j<cells_;++j) scores_[j]=block_scores_[j/c.block];
    selected_.clear();selected_.reserve(width);
    for (uint32_t i=0;i<count && selected_.size()<width;++i) {
        const uint32_t index=order[i];
        require(index<total,"QSA block order index outside the cache");
        const uint32_t first=index*c.block;
        const uint32_t take=std::min(c.block,cells_-first);
        for (uint32_t j=0;j<take && selected_.size()<width;++j) selected_.push_back(first+j);
    }
    require(selected_.size()==width,"QSA block order did not fill the selection");
    std::sort(selected_.begin(),selected_.end());
}
const float* QsaState::attention_cpu() {
    const auto& c=config_;
    require(valid_ && cells_,"QSA attention requires a prepared position");
    const size_t kv=size_t(c.kv_heads)*c.dimension;
    const uint32_t width=uint32_t(selected_.size());
    try {
        const double scale=c.attention_scale ? c.attention_scale : 1/std::sqrt(double(c.dimension));
        const unsigned workers=pool_ ? pool_->size() : 1;
        if (worker_scores_.size()<workers) { worker_scores_.resize(workers); worker_values_.resize(workers); }
        // Worker 0 (the caller, and the serial path) uses the planned
        // attention_scores_ buffer; other workers get their own.
        for (unsigned w=0;w<workers;++w) {
            if (w && worker_scores_[w].size()<width) worker_scores_[w].resize(width);
            if (worker_values_[w].size()<c.dimension) worker_values_[w].resize(c.dimension);
        }
        const uint32_t* selected=selected_.data();
        // One head. The value sum keeps, for every dimension, the cells in the
        // same order as before (cell-major loop, one accumulator per dimension),
        // so each output is the same sequence of double additions.
        auto head=[&](size_t index,unsigned worker) {
            const uint32_t h=uint32_t(index);
            double* scores=worker ? worker_scores_[worker].data() : attention_scores_.data();
            double* sums=worker_values_[worker].data();
            const uint32_t kh=h/(c.heads/c.kv_heads);double maximum=-INFINITY;
            const float* query=query_.data()+size_t(h)*c.dimension;
            for (uint32_t j=0;j<width;++j) {
                double dot=0;const float* key=keys_.data()+size_t(selected[j])*kv+size_t(kh)*c.dimension;
                for (uint32_t d=0;d<c.dimension;++d) dot+=double(query[d])*key[d];
                scores[j]=dot*scale;maximum=std::max(maximum,scores[j]);
            }
            double denominator=0;
            for (uint32_t j=0;j<width;++j) { scores[j]=std::exp(scores[j]-maximum);denominator+=scores[j]; }
            for (uint32_t d=0;d<c.dimension;++d) sums[d]=0;
            for (uint32_t j=0;j<width;++j) {
                const double s=scores[j];
                const float* value=values_.data()+(size_t(selected[j])*c.kv_heads+kh)*c.dimension;
                for (uint32_t d=0;d<c.dimension;++d) sums[d]+=s*value[d];
            }
            for (uint32_t d=0;d<c.dimension;++d)
                output_[size_t(h)*c.dimension+d]=float(sums[d]/denominator)*sigmoid(gate_[size_t(h)*c.dimension+d]);
        };
        if (pool_) pool_->run(c.heads,head);
        else for (uint32_t h=0;h<c.heads;++h) head(h,0);
        finite(output_.data(),output_.size());return output_.data();
    } catch (...) { valid_=false;throw; }
}
void QsaState::set_attention_output(const float* data) {
    require(valid_ && cells_ && data,"QSA GPU attention requires a prepared position and output");
    const size_t count=size_t(config_.heads)*config_.dimension;
    std::memcpy(output_.data(),data,count*4);
    finite(output_.data(),count);
}
const float* QsaState::step(const float* full,const float* k,const float* v,const float* iq,const float* raw) {
    prepare(full,k,v,iq,raw);
    return attention_cpu();
}
void QsaState::append_dense(const float* v,const float* k) {
    // Dense attention needs keys, values and the current query only. Nothing
    // here touches the indexer state: no index query, no pooling, no scores.
    const auto& c=config_;
    require(valid_ && v && k,"invalid dense QSA append");
    require(cells_<c.context,"QSA context capacity exhausted");
    const size_t kv=size_t(c.kv_heads)*c.dimension;
    finite(v,kv);finite(k,kv);
    try {
        std::memcpy(keys_.data()+size_t(cells_)*kv,k,kv*4);
        std::memcpy(values_.data()+size_t(cells_)*kv,v,kv*4);
        std::memcpy(current_value_.data(),v,kv*4);
        ++cells_;
        pooled_updated_=false;
        selected_.clear();
        block_scores_total_=0;
    } catch (...) { valid_=false;throw; }
}
void QsaState::select_all_cells() {
    require(valid_ && cells_,"QSA dense selection requires a cached cell");
    selected_.resize(cells_);
    for (uint32_t i=0;i<cells_;++i) selected_[i]=i;
}
void QsaState::truncate(uint32_t cells) {
    require(valid_,"QSA sequence requires reset after failure");
    require(cells<=cells_,"QSA truncation target is beyond the cache");
    cells_=cells;
    selected_.clear();
    block_scores_total_=0;
    pooled_updated_=false;
}
const float* QsaState::step_dense(const float* full,const float* k,const float* v) {
    const auto& c=config_;
    require(valid_,"QSA sequence requires reset after failure");
    require(cells_<c.context,"QSA context capacity exhausted");
    const size_t q=size_t(c.heads)*c.dimension,kv=size_t(c.kv_heads)*c.dimension;
    finite(full,2*q);finite(k,kv);
    try {
        const uint32_t pos=base_+cells_;
        for (uint32_t h=0;h<c.heads;++h) {
            auto* row=query_.data()+size_t(h)*c.dimension;
            normalize(full+size_t(h)*2*c.dimension,norms_.query,row,c.dimension);rotate(row,c.dimension,pos);
            std::memcpy(gate_.data()+size_t(h)*c.dimension,
                        full+size_t(h)*2*c.dimension+c.dimension,size_t(c.dimension)*4);
        }
        // The key is normalized and rotated here, then appended, so the cache
        // holds exactly what attention reads.
        for (uint32_t h=0;h<c.kv_heads;++h) {
            auto* row=key_.data()+size_t(h)*c.dimension;
            normalize(k+size_t(h)*c.dimension,norms_.key,row,c.dimension);rotate(row,c.dimension,pos);
        }
    } catch (...) { valid_=false;throw; }
    append_dense(v,key_.data());
    select_all_cells();
    return attention_cpu();
}
} // namespace ps5_native
