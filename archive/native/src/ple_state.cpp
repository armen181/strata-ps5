// SPDX-License-Identifier: MIT
#include "ps5_native/ple_state.hpp"
#include "ps5_native/snapshot.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace ps5_native {
namespace {
void require(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
float half(uint16_t bits) {
    require((bits&0x7c00)!=0x7c00,"nonfinite PLE table half scale/value");
    const int exponent=(bits>>10)&31;
    const float value=exponent ? std::ldexp(1.f+(bits&1023)/1024.f,exponent-15) : std::ldexp(float(bits&1023),-24);
    return bits&0x8000 ? -value : value;
}
uint16_t u16(const uint8_t* p) { return uint16_t(p[0]) | uint16_t(p[1])<<8; }
double sigmoid(double x) { return x>=0 ? 1/(1+std::exp(-x)) : std::exp(x)/(1+std::exp(x)); }
void finite(const float* p,size_t n) { for (size_t i=0;i<n;++i) require(std::isfinite(p[i]),"nonfinite PLE activation/constant"); }
}
void validate_ple_config(const PleConfig& c) {
    require(c.hidden && c.hidden<=32768 && c.streams>=2 && c.streams<=16 &&
            c.ngram>=2 && c.ngram<=8 && c.heads_per_ngram && c.heads_per_ngram<=64 &&
            c.heads()<=64 && c.head_dimension && c.head_dimension<=4096 &&
            uint64_t(c.heads())*c.head_dimension==c.hidden && c.kernel && c.kernel<=32 &&
            c.vocabulary && c.vocabulary<=INT32_MAX && c.eos<c.vocabulary &&
            std::isfinite(c.epsilon) && c.epsilon>0,"invalid PLE geometry");
    require(c.multipliers.size()==c.ngram && c.offsets.size()==c.heads() && c.vocab_sizes.size()==c.heads(),
            "invalid PLE hash constant counts");
    for (uint32_t h=0;h<c.heads();++h)
        require(c.vocab_sizes[h] && uint64_t(c.offsets[h])+c.vocab_sizes[h]<=INT32_MAX,"invalid PLE head row range");
}
PleHash::PleHash(PleConfig c) : config_(std::move(c)) {
    validate_ple_config(config_);previous_.resize(config_.ngram-1);rows_.resize(config_.heads());reset();
}
void PleHash::reset() { std::fill(previous_.begin(),previous_.end(),-1); }
const std::vector<uint32_t>& PleHash::step(int32_t token) {
    const auto& c=config_;require(token>=0 && uint32_t(token)<c.vocabulary,"invalid PLE token ID");
    uint64_t mixed=uint64_t(token)*c.multipliers[0];bool cut=false;
    for (uint32_t s=1;s<c.ngram;++s) {
        const int32_t old=previous_[s-1];cut=cut || old<0 || uint32_t(old)==c.eos;
        mixed^=uint64_t(cut ? c.eos : uint32_t(old))*c.multipliers[s];
        const uint32_t base=(s-1)*c.heads_per_ngram;
        for (uint32_t g=0;g<c.heads_per_ngram;++g) {
            const uint32_t h=base+g;rows_[h]=uint32_t(mixed%c.vocab_sizes[h]+c.offsets[h]);
        }
    }
    for (size_t i=previous_.size()-1;i>0;--i) previous_[i]=previous_[i-1];
    previous_[0]=token;return rows_;
}
std::vector<uint8_t> PleHash::snapshot() const {
    SnapshotWriter w;
    w.u32(0x504c4831); w.u32(1); w.u32(config_.ngram); w.u32(uint32_t(previous_.size()));
    w.raw(previous_.data(), previous_.size()*sizeof(int32_t));
    return w.finish();
}
void PleHash::restore(const std::vector<uint8_t>& data) {
    SnapshotReader r(data);
    if (r.u32() != 0x504c4831 || r.u32() != 1) throw std::runtime_error("unknown PLE hash snapshot");
    if (r.u32() != config_.ngram || r.u32() != uint32_t(previous_.size()))
        throw std::runtime_error("PLE hash snapshot geometry differs");
    r.raw(previous_.data(), previous_.size()*sizeof(int32_t));
    r.end();
}
PleTable::PleTable(ExpertSpan s,std::shared_ptr<ReadSource> source,uint32_t max_rows,size_t budget,bool cache_rows)
    : span_(s),source_(std::move(source)),max_rows_(max_rows) {
    require(source_ && s.rows && s.columns && s.columns<=32768 && max_rows && max_rows<=2048,
            "invalid PLE table geometry/source");
    uint64_t row=0;
    if (s.type==20) { require(s.columns%32==0,"IQ4_NL table width must be a multiple of 32");row=uint64_t(s.columns/32)*18; }
    else if (s.type==0 || s.type==1 || s.type==30) row=uint64_t(s.columns)*(s.type==0 ? 4 : 2);
    else throw std::runtime_error("unsupported PLE table type");
    require(s.row_bytes==row && uint64_t(s.rows)*row==s.bytes,"invalid PLE table byte span");
    require(s.offset<=source_->info().size && s.bytes<=source_->info().size-s.offset,"PLE table outside source");
    require(uint64_t(max_rows)*s.columns*4<=budget && budget<=(256U<<20),"PLE table output budget exceeded");
    // Immutable small-row cache: bounded by the declared output budget and
    // the number of distinct rows in the table. A hit does no source read.
    const uint64_t cache_budget = std::min<uint64_t>(uint64_t(budget) / 2, 16ULL << 20);
    max_cached_rows_ = cache_rows ? uint32_t(std::min<uint64_t>(s.rows, cache_budget / (row + uint64_t(s.columns) * 4))) : 0;
    raw_.resize(s.row_bytes);result_.resize(size_t(max_rows)*s.columns);
}
const float* PleTable::gather(const uint32_t* rows,uint32_t count) {
    require(rows && count && count<=max_rows_,"invalid PLE gather row count");
    for (uint32_t i=0;i<count;++i) require(rows[i]<span_.rows,"PLE gather row outside table");
    std::map<uint32_t,uint32_t> seen;
    static const int code[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for (uint32_t i=0;i<count;++i) {
        float* out=result_.data()+size_t(i)*span_.columns;
        const auto found=seen.emplace(rows[i],i);
        if (!found.second) { std::memcpy(out,result_.data()+size_t(found.first->second)*span_.columns,size_t(span_.columns)*4);continue; }
        const auto cached=cache_.find(rows[i]);
        if (cached!=cache_.end()) { std::memcpy(out,cached->second.data(),size_t(span_.columns)*4);continue; }
        source_->read_exact(span_.offset+uint64_t(rows[i])*span_.row_bytes,raw_.size(),raw_.data());
        std::vector<float> decoded(size_t(span_.columns));
        for (uint32_t d=0;d<span_.columns;++d) {
            if (span_.type==20) {
                const uint8_t* b=raw_.data()+size_t(d/32)*18;const auto j=d%32;
                decoded[d]=half(u16(b))*code[(b[2+j%16]>>(4*(j/16)))&15];
            } else if (span_.type==1) decoded[d]=half(u16(raw_.data()+2*d));
            else if (span_.type==30) { const uint32_t bits=uint32_t(u16(raw_.data()+2*d))<<16;std::memcpy(&decoded[d],&bits,4); }
            else std::memcpy(&decoded[d],raw_.data()+4*d,4);
        }
        finite(decoded.data(),span_.columns);
        std::memcpy(out,decoded.data(),size_t(span_.columns)*4);
        if (cache_.size() < max_cached_rows_) cache_.emplace(rows[i],std::move(decoded));
    }
    return result_.data();
}
PleState::PleState(PleConfig c,PleConstants w,size_t budget) : config_(std::move(c)),constants_(std::move(w)) {
    validate_ple_config(config_);const auto& p=config_;const uint64_t channels=uint64_t(p.hidden)*p.streams;
    history_length_=(p.kernel-1)*p.ngram;
    const uint64_t floats=channels*(history_length_+3ULL)+3*channels+channels*p.kernel;
    require(budget && budget<=(256U<<20) && floats*4<=budget,"PLE state/constant budget exceeded");
    require(constants_.key_norm.size()==channels && constants_.query_norm.size()==channels &&
            constants_.conv_norm.size()==channels && constants_.conv.size()==channels*p.kernel,"invalid PLE constant shapes");
    for (const auto* v : {&constants_.key_norm,&constants_.query_norm,&constants_.conv_norm,&constants_.conv}) finite(v->data(),v->size());
    history_.resize(size_t(channels)*history_length_);normalized_.resize(size_t(channels));
    gated_.resize(size_t(channels));output_.resize(size_t(channels));reset();
}
void PleState::reset() { std::fill(history_.begin(),history_.end(),0.f);size_=0;cursor_=0;valid_=true; }
uint64_t PleState::checkpoint_bytes() const {
    // 11 u32 header words plus the history ring, which is the only large blob
    // snapshot() writes for this component.
    return 11 * 4 + uint64_t(history_.size()) * 4;
}
std::vector<uint8_t> PleState::snapshot() const {
    SnapshotWriter w;
    w.u32(0x504c5331); w.u32(1);
    w.u32(config_.hidden); w.u32(config_.streams); w.u32(config_.kernel); w.u32(config_.ngram);
    w.u32(config_.heads()); w.u32(config_.head_dimension); w.u32(config_.vocabulary);
    w.u32(history_length_); w.u32(cursor_); w.u64(size_); w.boolean(valid_);
    w.raw(history_.data(), history_.size()*4);
    return w.finish();
}
void PleState::restore(const std::vector<uint8_t>& data) {
    SnapshotReader r(data);
    if (r.u32() != 0x504c5331 || r.u32() != 1) throw std::runtime_error("unknown PLE state snapshot");
    if (r.u32()!=config_.hidden || r.u32()!=config_.streams || r.u32()!=config_.kernel || r.u32()!=config_.ngram ||
        r.u32()!=config_.heads() || r.u32()!=config_.head_dimension || r.u32()!=config_.vocabulary ||
        r.u32()!=history_length_)
        throw std::runtime_error("PLE state snapshot geometry differs");
    const uint32_t cursor=r.u32();
    const uint64_t size=r.u64();
    const bool valid=r.boolean();
    if (history_length_ ? cursor>=history_length_ : cursor!=0)
        throw std::runtime_error("PLE snapshot cursor is invalid");
    r.raw(history_.data(), history_.size()*4);
    r.end();
    cursor_=cursor;size_=size;valid_=valid;
}
const float* PleState::step(const float* hidden,const float* key,const float* value) {
    require(valid_,"PLE state requires reset after failure");require(hidden && key && value,"null PLE activation");
    const auto& c=config_;const size_t channels=size_t(c.hidden)*c.streams;
    finite(hidden,channels);finite(key,channels);finite(value,c.hidden);
    require(size_!=UINT64_MAX,"PLE sequence length overflow");
    try {
        for (uint32_t s=0;s<c.streams;++s) {
            const size_t base=size_t(s)*c.hidden;double ksq=0,qsq=0;
            for (uint32_t d=0;d<c.hidden;++d) { ksq+=double(key[base+d])*key[base+d];qsq+=double(hidden[base+d])*hidden[base+d]; }
            const double ki=1/std::sqrt(ksq/c.hidden+c.epsilon),qi=1/std::sqrt(qsq/c.hidden+c.epsilon);
            double dot=0;
            for (uint32_t d=0;d<c.hidden;++d) {
                const float k=float(key[base+d]*ki*constants_.key_norm[base+d]);
                const float q=float(hidden[base+d]*qi*constants_.query_norm[base+d]);
                require(std::isfinite(k) && std::isfinite(q),"nonfinite PLE normalized key/query");dot+=double(k)*q;
            }
            const float score=float(dot/std::sqrt(double(c.hidden)));
            require(std::isfinite(score),"nonfinite PLE dot score");
            const double signed_root=score==0 ? 0 : std::copysign(std::sqrt(std::max(1e-6,double(std::fabs(score)))),score);
            const float gate=float(sigmoid(signed_root));double square=0;
            for (uint32_t d=0;d<c.hidden;++d) { const float v=gate*value[d];gated_[base+d]=v;square+=double(v)*v; }
            const double inv=1/std::sqrt(square/c.hidden+c.epsilon);
            for (uint32_t d=0;d<c.hidden;++d) normalized_[base+d]=float(gated_[base+d]*inv*constants_.conv_norm[base+d]);
        }
        finite(normalized_.data(),channels);finite(gated_.data(),channels);
        for (size_t d=0;d<channels;++d) {
            double conv=0;
            for (uint32_t tap=0;tap<c.kernel;++tap) {
                const uint32_t lag=(c.kernel-1-tap)*c.ngram;
                const float x=!lag ? normalized_[d] : history_[(size_t(cursor_+history_length_-lag)%history_length_)*channels+d];
                conv+=double(x)*constants_.conv[d*c.kernel+tap];
            }
            const float silu=float(conv*sigmoid(conv));output_[d]=hidden[d]+(gated_[d]+silu);
        }
        finite(output_.data(),channels);
        if (history_length_) {
            std::memcpy(history_.data()+size_t(cursor_)*channels,normalized_.data(),channels*4);
            cursor_=(cursor_+1)%history_length_;
        }
        ++size_;return output_.data();
    } catch (...) { invalidate();throw; }
}
} // namespace ps5_native
