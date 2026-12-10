// SPDX-License-Identifier: MIT
#pragma once
#include "ps5_native/expert_stream.hpp"
#include <map>

namespace ps5_native {
struct PleConfig {
    uint32_t hidden=2560, streams=4, head_dimension=160;
    uint32_t ngram=3, heads_per_ngram=8, kernel=4, eos=0, vocabulary=0;
    float epsilon=1e-6f;
    std::vector<uint64_t> multipliers;
    std::vector<uint32_t> offsets, vocab_sizes;
    uint32_t heads() const { return (ngram-1)*heads_per_ngram; }
};
void validate_ple_config(const PleConfig&);

// One contiguous text sequence. Missing predecessors are EOS. An EOS in the
// history cuts older context; the current EOS does not cut its own context.
class PleHash {
public:
    explicit PleHash(PleConfig);
    void reset();
    const std::vector<uint32_t>& step(int32_t token);
    std::vector<uint8_t> snapshot() const;
    void restore(const std::vector<uint8_t>&);
private:
    PleConfig config_;
    std::vector<int32_t> previous_;
    std::vector<uint32_t> rows_;
};

// Bounded, read-only sparse gather. Only standard IQ4_NL/F32/F16/BF16 rows are
// accepted. Reads exact row spans, deduplicates rows within a call and never
// maps the whole table. No persistent cache or asynchronous I/O in this path.
class PleTable {
public:
    PleTable(ExpertSpan, std::shared_ptr<ReadSource>, uint32_t max_rows=512,
             size_t output_budget=16U<<20, bool cache_rows=false);
    const float* gather(const uint32_t* rows,uint32_t count);
private:
    ExpertSpan span_;
    std::shared_ptr<ReadSource> source_;
    uint32_t max_rows_ = 0, max_cached_rows_ = 0;
    std::vector<uint8_t> raw_;
    std::vector<float> result_;
    std::map<uint32_t, std::vector<float>> cache_;
};

struct PleConstants { std::vector<float> key_norm, query_norm, conv_norm, conv; };
// CPU correctness path for the projected PLE sublayer. FP32 storage, FP64
// norm/dot/convolution reductions. History stores normalized gated values in
// a ring; convolution weights use GGUF [channel][tap] order. Not thread-safe.
class PleState {
public:
    PleState(PleConfig,PleConstants,size_t budget=16U<<20);
    void reset();
    void invalidate() { valid_=false; }
    bool valid() const { return valid_; }
    uint64_t size() const { return size_; }
    const PleConfig& config() const { return config_; }
    const float* step(const float* hidden,const float* key,const float* value);
    std::vector<uint8_t> snapshot() const;
    void restore(const std::vector<uint8_t>&);
    // Serialized snapshot size, without building one.
    uint64_t checkpoint_bytes() const;
    // Metadata mirror for the optional GPU path: it keeps size()/valid()
    // coherent without touching the CPU history or constants.
    void mirror_metadata(uint64_t size,bool valid) { size_=size;valid_=valid; }
private:
    PleConfig config_;
    PleConstants constants_;
    uint32_t history_length_=0,cursor_=0;
    uint64_t size_=0;
    bool valid_=true;
    std::vector<float> history_,normalized_,gated_,output_;
};
} // namespace ps5_native
